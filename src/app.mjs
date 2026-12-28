// @ts-check
import {createHash} from 'node:crypto';
import {existsSync} from 'node:fs';
import {join} from 'node:path';
import express from 'express';
import multer from 'multer';
import {AppError, safeCode} from './errors.mjs';
import {authenticate} from './auth.mjs';
import {rateLimiter, concurrencyGate} from './limits.mjs';
import {planStore} from './plan-store.mjs';
import {responseCache} from './response-cache.mjs';
import {incidentLog} from './incidents.mjs';
import {keyVault} from './vault.mjs';
import {UserStore} from './store.mjs';
import {chatService} from './service.mjs';
import {extractDocument, imageMime} from './documents.mjs';
import {evidenceSummary} from './evidence.mjs';
import {committedUsd, utcDay} from './ledger.mjs';
import {modelCatalog, checkedModel, modelKey, LABELS, priceOf, pricingFor} from './catalog.mjs';
import {EXECUTABLE_PROVIDER_IDS, PROVIDERS, isLocalProvider, release, customEndpoint} from './engine.mjs';

const UPLOAD_BYTES = 10 * 1024 * 1024;
const LOOPBACK_HOST = /^(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$/;
// Engine and app codes that say "you asked for something not possible" rather than "we broke".
const CLIENT_CODES = new Set(['cloud_consent_required', 'estimated_budget_exceeded', 'missing_price_estimate', 'no_qualified_provider', 'no_capable_provider', 'fresh_evidence_required', 'insufficient_accuracy',
  'credential_in_input', 'duplicate_model', 'invalid_prompt', 'invalid_check', 'invalid_limits', 'invalid_providers', 'invalid_routing', 'invalid_qualification', 'invalid_cascade', 'invalid_retry', 'retry_budget_exceeded',
  'total_limit_exceeded', 'cloud_call_limit', 'custom_key_reuse', 'invalid_custom_endpoint', 'invalid_gemini_model', 'invalid_context_budget', 'required_context_exceeds_budget', 'invalid_accuracy_profile', 'evidence_day_changed',
  'performance_day_changed', 'invalid_judge_input', 'invalid_judge_candidates', 'duplicate_judge_model', 'judge_provider_not_distinct', 'judge_cloud_approval_and_budget_required', 'privacy_local_only_violation',
  'privacy_provider_not_allowed']);

/** @param {{config: import('./config.mjs').Config}} deps @returns {import('express').RequestHandler} */
function securityHeaders({config}) {
  const authDomain = `https://${config.firebaseProjectId}.firebaseapp.com`;
  const csp = ["default-src 'none'", "base-uri 'none'", "form-action 'none'", "frame-ancestors 'none'", "object-src 'none'",
    "script-src 'self' https://www.gstatic.com https://apis.google.com", "style-src 'self' https://fonts.googleapis.com", 'font-src https://fonts.gstatic.com',
    "img-src 'self' data: https://*.googleusercontent.com", "connect-src 'self' https://identitytoolkit.googleapis.com https://securetoken.googleapis.com",
    `frame-src ${authDomain}`].join('; ');
  return (_req, res, next) => {
    res.set({
      'Content-Security-Policy': csp, 'X-Content-Type-Options': 'nosniff', 'X-Frame-Options': 'DENY', 'Referrer-Policy': 'strict-origin-when-cross-origin',
      'Permissions-Policy': 'camera=(), microphone=(), geolocation=()', 'Cross-Origin-Opener-Policy': 'same-origin-allow-popups', 'Cross-Origin-Resource-Policy': 'same-origin',
      ...(config.production ? {'Strict-Transport-Security': 'max-age=31536000'} : {}),
    });
    next();
  };
}
/** Tokens travel in a header, so classic CSRF has no cookie to ride on. Foreign origins are still
 * refused, which also protects the account-free local mode. @param {import('./config.mjs').Config} config @returns {import('express').RequestHandler} */
function sameOrigin(config) {
  return (req, _res, next) => {
    if (config.authMode === 'local' && !LOOPBACK_HOST.test(req.get('host') ?? '')) throw new AppError('forbidden_host', 403); // DNS rebinding
    const origin = req.get('origin');
    if (origin !== undefined) {
      let host = null;
      try { host = new URL(origin).host; } catch { /* "null" and malformed origins are foreign */ }
      if (host !== req.get('host') && !config.allowedOrigins.includes(origin)) throw new AppError('forbidden_origin', 403);
    } else if (req.get('sec-fetch-site') === 'cross-site') throw new AppError('forbidden_origin', 403);
    next();
  };
}

/**
 * @param {{config: import('./config.mjs').Config, fetcher?: typeof fetch, now?: () => number,
 *   keyFor?: (kid: string) => Promise<import('node:crypto').KeyObject | null>, log?: (entry: Record<string, unknown>) => void}} options
 */
export function createApp({config, fetcher, now = Date.now, keyFor, log = entry => console.log(JSON.stringify(entry))}) {
  const store = new UserStore({dir: config.dataDir, legacyFile: config.legacyFile});
  const vault = keyVault({store, vaultKey: config.vaultKey, now});
  const plans = planStore({ttlMs: config.planTtlMs, now}), cache = responseCache({ttlMs: config.cacheTtlMs, now}), incidents = incidentLog({now});
  const service = chatService({config, store, vault, plans, cache, incidents, fetcher, now});
  const {limits} = config;
  const perIp = rateLimiter({perMinute: limits.ipPerMinute, now}), perUser = rateLimiter({perMinute: limits.userPerMinute, now});
  const perExecution = rateLimiter({perMinute: limits.executePerMinute, now}), perUpload = rateLimiter({perMinute: limits.uploadsPerMinute, now});
  const running = concurrencyGate({perUser: limits.concurrentPerUser, global: limits.concurrentGlobal}), parsing = concurrencyGate({perUser: 1, global: 3});
  const shutdown = new AbortController();

  const app = express();
  app.disable('x-powered-by');
  app.set('etag', false);
  app.set('trust proxy', config.trustProxy);
  app.use(securityHeaders({config}));
  app.get('/healthz', (_req, res) => { res.set('Cache-Control', 'no-store').json({status: 'ok', engine: release.version}); });

  const api = express.Router();
  api.use((req, res, next) => { res.set('Cache-Control', 'no-store'); perIp(req.ip ?? 'unknown'); next(); });
  api.use(sameOrigin(config));
  api.get('/config', (_req, res) => { res.json({authMode: config.authMode, engine: release.version}); });
  api.use(authenticate(config, {keyFor, now}));
  api.use((_req, res, next) => { perUser(res.locals.uid); next(); });
  const json = express.json({limit: '2mb', strict: true});

  /** Work stops when the browser goes away, on shutdown, or at the overall deadline.
   * @template T @param {import('express').Response} res @param {(signal: AbortSignal) => Promise<T>} work */
  async function execute(res, work) {
    const {uid} = res.locals;
    perExecution(uid);
    const leave = running.enter(uid), gone = new AbortController();
    const onClose = () => { if (!res.writableEnded) gone.abort(); };
    const onShutdown = () => gone.abort();
    // A plain timer instead of AbortSignal.any/timeout: nothing outlives the request.
    const deadline = setTimeout(() => gone.abort(), config.totalDeadlineMs);
    res.on('close', onClose);
    shutdown.signal.addEventListener('abort', onShutdown, {once: true});
    try {
      const out = await work(gone.signal);
      if (!res.destroyed) res.json(out);
    } finally {
      clearTimeout(deadline);
      res.off('close', onClose);
      shutdown.signal.removeEventListener('abort', onShutdown);
      leave();
    }
  }

  api.get('/me', (_req, res) => {
    const {uid} = res.locals, user = store.get(uid), nowMs = now(), pricing = pricingFor(config, user);
    /** @param {{provider: string, model: string}} m */
    const price = m => {
      if (isLocalProvider(m.provider)) return null;
      const entry = priceOf(pricing, m.provider, m.model, nowMs);
      return entry ? {input: entry.rates.inputUsdPerMillion, output: entry.rates.outputUsdPerMillion, source: entry.source.reference, checkedOn: entry.retrievedAt, own: entry.source.kind === 'operator_entry'} : null;
    };
    res.json({
      providers: EXECUTABLE_PROVIDER_IDS.filter((/** @type {string} */ p) => (config.localModels || !isLocalProvider(p)) && (p !== 'custom' || config.customHosts.length)).map((/** @type {string} */ p) => {
        const key = isLocalProvider(p) ? null : service.keyOf(uid, p);
        return {id: p, label: LABELS[/** @type {'openai'} */ (p)], local: isLocalProvider(p), key: isLocalProvider(p) ? 'not_needed' : key?.source ?? 'missing', kind: PROVIDERS[/** @type {'openai'} */ (p)].kind};
      }),
      models: modelCatalog(config).map((/** @type {any} */ m) => ({provider: m.provider, model: m.model, label: m.label, default: m.default === true, vision: m.vision === true, shutdownOn: m.shutdownOn ?? null, price: price(m)})),
      rates: user.rates, custom: user.custom, customHosts: config.customHosts, keysPersistent: vault.persistent,
      budget: user.budget, spentTodayUsd: committedUsd(user, utcDay(nowMs)), usageToday: user.ledger[utcDay(nowMs)] ? {calls: user.ledger[utcDay(nowMs)].calls, unpricedCalls: user.ledger[utcDay(nowMs)].unpricedCalls, uncertainCalls: user.ledger[utcDay(nowMs)].uncertainCalls} : {calls: 0, unpricedCalls: 0, uncertainCalls: 0},
      votes: user.votes, legacyVotes: user.legacy?.votes ?? null, totalChats: user.totalChats,
    });
  });
  api.get('/evidence', (_req, res) => { res.json(evidenceSummary(store.get(res.locals.uid), now())); });

  api.put('/keys/:provider', json, async (req, res) => {
    const {uid} = res.locals;
    await vault.save(uid, req.params.provider, req.body?.key);
    incidents.clear(uid, String(req.params.provider));
    res.json({saved: true, persistent: vault.persistent});
  });
  api.delete('/keys/:provider', async (req, res) => {
    await vault.remove(res.locals.uid, req.params.provider);
    incidents.clear(res.locals.uid, String(req.params.provider));
    res.json({removed: true});
  });
  api.put('/settings', json, async (req, res) => {
    const {uid} = res.locals, b = req.body;
    if (b === null || typeof b !== 'object' || Array.isArray(b) || Object.keys(b).some(k => !['budget', 'custom', 'rate'].includes(k))) throw new AppError('invalid_settings');
    const user = store.get(uid), usd = (/** @type {any} */ v, /** @type {number} */ max) => v === null || typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= max;
    if (b.budget !== undefined && (!b.budget || !usd(b.budget.perRequestUsd, 1000) || !usd(b.budget.dailyUsd, 100_000))) throw new AppError('invalid_budget');
    if (b.custom !== undefined && b.custom !== null) {
      if (typeof b.custom?.host !== 'string' || !config.customHosts.includes(b.custom.host)) throw new AppError('custom_host_not_allowed', 403);
      customEndpoint({SUMAI_CUSTOM_TRUSTED_HOST: b.custom.host, SUMAI_CUSTOM_ENDPOINT: `https://${b.custom.host}/v1/chat/completions`});
    }
    let rateKey = null;
    if (b.rate !== undefined) {
      const m = checkedModel(b.rate?.provider, b.rate?.model);
      rateKey = modelKey(m.provider, m.model);
      if (isLocalProvider(m.provider) || !(b.rate.inputUsdPerMillion === null || typeof b.rate.inputUsdPerMillion === 'number' && usd(b.rate.inputUsdPerMillion, 100_000) && typeof b.rate.outputUsdPerMillion === 'number' && usd(b.rate.outputUsdPerMillion, 100_000)) ||
        !Object.hasOwn(user.rates, rateKey) && Object.keys(user.rates).length >= 50) throw new AppError('invalid_rate');
    }
    // Everything is valid; apply it together.
    if (b.budget) user.budget = {perRequestUsd: b.budget.perRequestUsd, dailyUsd: b.budget.dailyUsd};
    if (b.custom !== undefined) user.custom = b.custom && {host: b.custom.host};
    if (rateKey) {
      if (b.rate.inputUsdPerMillion === null) delete user.rates[rateKey];
      else user.rates[rateKey] = {inputUsdPerMillion: b.rate.inputUsdPerMillion, outputUsdPerMillion: b.rate.outputUsdPerMillion, setOn: utcDay(now())};
    }
    await store.save(uid);
    res.json({saved: true});
  });
  api.post('/vote', json, async (req, res) => {
    const {uid} = res.locals, m = checkedModel(req.body?.provider, req.body?.model), v = req.body?.vote, was = req.body?.previous ?? null;
    if (![1, -1].includes(v) || ![1, -1, null].includes(was)) throw new AppError('invalid_vote');
    const user = store.get(uid), key = modelKey(m.provider, m.model);
    if (!Object.hasOwn(user.votes, key) && Object.keys(user.votes).length >= 200) throw new AppError('invalid_vote');
    const row = user.votes[key] ??= {up: 0, down: 0};
    if (was === 1 && row.up > 0) row.up--;
    if (was === -1 && row.down > 0) row.down--;
    if (v === 1) row.up++; else row.down++;
    await store.save(uid);
    res.json({votes: user.votes});
  });
  api.delete('/data', async (_req, res) => {
    const {uid} = res.locals;
    vault.forget(uid);
    cache.forget(uid);
    plans.forget(uid);
    incidents.clear(uid);
    await store.erase(uid);
    res.json({erased: true});
  });

  api.post('/plan', json, (req, res) => { res.json(service.plan(res.locals.uid, req.body)); });
  api.post('/chat', json, (req, res) => execute(res, signal => service.execute({uid: res.locals.uid, body: req.body, signal})));
  api.post('/judge/plan', json, (req, res) => { res.json(service.judgePlan(res.locals.uid, req.body)); });
  api.post('/judge', json, (req, res) => execute(res, signal => service.judge({uid: res.locals.uid, body: req.body, signal})));

  // Uploads stay in memory: no file with a user's content is ever left on the server's disk.
  const upload = multer({storage: multer.memoryStorage(), limits: {fileSize: UPLOAD_BYTES, files: 1, fields: 2, fieldSize: 64_000, parts: 4, headerPairs: 50}});
  /** @param {string} field @returns {import('express').RequestHandler} */
  const single = field => {
    const parse = upload.single(field);
    return (req, res, next) => {
      perUpload(res.locals.uid);
      const leave = parsing.enter(res.locals.uid);
      res.once('close', leave);
      parse(req, res, error => {
        if (!error) { next(); return; }
        next(new AppError(error?.code === 'LIMIT_FILE_SIZE' ? 'file_too_large' : 'invalid_upload', error?.code === 'LIMIT_FILE_SIZE' ? 413 : 400));
      });
    };
  };
  api.post('/upload', single('file'), async (req, res) => {
    if (!req.file) throw new AppError('invalid_upload');
    // multer hands over the raw header bytes as latin1; restore non-ASCII names.
    const filename = Buffer.from(req.file.originalname, 'latin1').toString('utf8').replace(/[\p{Cc}\p{Cf}]/gu, '').slice(-200);
    const out = await extractDocument(req.file.buffer, filename);
    res.json({...out, filename});
  });
  api.post('/image/plan', json, (req, res) => {
    const {image, request} = req.body ?? {};
    if (!/^[0-9a-f]{64}$/.test(image?.sha256 ?? '') || !['image/jpeg', 'image/png', 'image/webp', 'image/gif'].includes(image?.mimeType) || !Number.isSafeInteger(image?.bytes) || !request || typeof request !== 'object') throw new AppError('invalid_upload');
    res.json(service.imagePlan(res.locals.uid, request, {sha256: image.sha256, mimeType: image.mimeType, bytes: image.bytes}));
  });
  api.post('/image', single('image'), async (req, res) => {
    if (!req.file) throw new AppError('invalid_upload');
    const mimeType = imageMime(req.file.buffer);
    if (!mimeType) throw new AppError('unsupported_file', 415);
    /** @type {any} */
    let body;
    try { body = JSON.parse(req.body.request); } catch { throw new AppError('invalid_upload'); }
    if (!body || typeof body !== 'object') throw new AppError('invalid_upload');
    const data = req.file.buffer, image = {sha256: createHash('sha256').update(data).digest('hex'), mimeType, bytes: data.length};
    await execute(res, signal => service.image({uid: res.locals.uid, body, image, data, signal}));
  });
  api.use((_req, _res, next) => { next(new AppError('not_found', 404)); });
  app.use('/api', api);

  const site = config.production && existsSync(join(config.distDir, 'index.html')) ? config.distDir : config.publicDir;
  app.use(express.static(site, {index: 'index.html', dotfiles: 'deny', setHeaders: (res, path) => { res.set('Cache-Control', /-[A-Z0-9]{8}\.(?:js|css)$/.test(path) ? 'public, max-age=31536000, immutable' : 'no-cache'); }}));
  app.use((_req, res) => { res.status(404).json({error: 'not_found'}); });

  /** @param {any} error @param {import('express').Request} req @param {import('express').Response} res @param {import('express').NextFunction} next @returns {void} */
  const onError = (error, req, res, next) => {
    if (res.headersSent) { next(error); return; }
    const type = typeof error?.type === 'string' ? error.type : '';
    let status = 500, code = 'internal_error', details;
    if (error instanceof AppError) ({status, code, details} = error);
    else if (type === 'entity.too.large') { status = 413; code = 'request_too_large'; }
    else if (type.startsWith('entity.') || type.startsWith('encoding.') || type.startsWith('charset.') || error?.status === 400) { status = 400; code = 'invalid_request'; }
    else {
      const engineCode = safeCode(error);
      if (engineCode && (CLIENT_CODES.has(engineCode) || /^missing_or_invalid_(?:key|model)_[a-z]+$/.test(engineCode))) { status = 400; code = engineCode; }
      // Unknown failures are logged by code and place only; messages may quote user text.
      else log({event: 'request_failed', method: req.method, path: req.route?.path ?? 'unmatched', code: engineCode ?? 'unknown', name: typeof error?.name === 'string' ? error.name.slice(0, 40) : 'unknown', at: String(error?.stack ?? '').split('\n').find(l => l.includes('/src/'))?.trim().replace(/^at .*\/src\//, 'src/').slice(0, 80) ?? null});
    }
    if (details?.retryAfterSeconds) res.set('Retry-After', String(details.retryAfterSeconds));
    if (status === 401) res.set('WWW-Authenticate', 'Bearer');
    res.status(status).json({error: code, ...(details ? {details} : {})});
  };
  app.use(onError);

  return {
    app, store,
    internals: {plans, cache, running},
    async close() { shutdown.abort(); await store.close(); },
  };
}
