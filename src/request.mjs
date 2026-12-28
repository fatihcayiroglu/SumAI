// @ts-check
// Turns an untrusted browser request into one RC103 engine request. Everything the engine
// guards (consent, privacy, budget, capability, evidence rules) is passed to it, not redone here.
import {AppError, safeCode} from './errors.mjs';
import {planDetails, classifyDifficulty, isLocalProvider, freshEvidence, DIFFICULTIES} from './engine.mjs';
import {checkedModel, contextWindow, pricingFor, providerInfo} from './catalog.mjs';
import {modePrompt, TASK_OF_MODE, ANSWER_ONLY} from './prompts.mjs';
import {TASKS, MIN_SAMPLES, performanceEvidence, performancePolicy, evidenceTimeline, caseHash, assertNewCase} from './evidence.mjs';
import {utcDay} from './ledger.mjs';

const FIELDS = new Set(['question', 'history', 'document', 'mode', 'lang', 'targets', 'strategy', 'policy', 'task', 'difficulty', 'maxTokens', 'timeoutMs', 'budgetUsd',
  'retry', 'check', 'recordEvaluation', 'localOnly', 'consent', 'minAccuracyPercent', 'maxP95LatencyMs', 'maxTargets', 'previous', 'planId']);
// Same rule as the engine: these policies only make sense when models are tried one by one.
export const POLICIES = ['given-order', 'local-first', 'lowest-estimate', 'observed-performance', 'recent-performance', 'observed-accuracy', 'accuracy-cost', 'difficulty-adaptive', 'adaptive-cascade', 'qualified-cost'];
const EVIDENCE_POLICIES = new Set(['observed-performance', 'recent-performance', 'observed-accuracy', 'accuracy-cost', 'difficulty-adaptive', 'adaptive-cascade', 'qualified-cost']);
const STICKY_POLICIES = new Set(['given-order', 'local-first', 'lowest-estimate', 'observed-performance', 'observed-accuracy']);
const NO_RETRY_POLICIES = new Set(['adaptive-cascade', 'qualified-cost']);
const MESSAGE_LIMIT = 6000, DOC_CHUNK = 4000, DOC_CHUNKS = 8, HISTORY_BLOCKS = 15;

/** @param {any} x */
const object = x => x !== null && typeof x === 'object' && !Array.isArray(x);
/** @param {any} v @param {number} min @param {number} max @param {number} fallback @param {string} code */
function integer(v, min, max, fallback, code) {
  if (v === undefined || v === null) return fallback;
  if (!Number.isSafeInteger(v) || v < min || v > max) throw new AppError(code);
  return v;
}
/** @param {any} v @param {readonly string[]} allowed @param {string} fallback @param {string} code */
function choice(v, allowed, fallback, code) {
  if (v === undefined || v === null) return fallback;
  if (typeof v !== 'string' || !allowed.includes(v)) throw new AppError(code);
  return v;
}
/** @param {any} v @param {string} code */
function flag(v, code) {
  if (v === undefined) return false;
  if (typeof v !== 'boolean') throw new AppError(code);
  return v;
}
/** Keeps head and tail and says so, instead of dropping text silently. @param {string} s */
const clip = s => s.length <= MESSAGE_LIMIT ? s : s.slice(0, 4000) + '\n[…]\n' + s.slice(-(MESSAGE_LIMIT - 4100));

/** Consent names the cloud providers the user agreed to, one by one.
 * @param {any} raw @param {{provider: string}[]} targets @param {boolean} localOnly */
export function consentFor(raw, targets, localOnly) {
  const cloud = [...new Set(targets.map(t => t.provider).filter(p => !isLocalProvider(p)))];
  if (localOnly) {
    // Checked here and again by the engine's own local_only privacy policy.
    if (cloud.length) throw new AppError('privacy_local_only_violation', 403, {providers: cloud});
    return {allowCloud: false, privacy: {mode: 'local_only'}};
  }
  if (!cloud.length) return {allowCloud: false, privacy: {mode: 'local_only'}};
  const agreed = object(raw) && raw.allowCloud === true && Array.isArray(raw.providers) ? raw.providers.filter((/** @type {any} */ p) => typeof p === 'string') : [];
  const missing = cloud.filter(p => !agreed.includes(p));
  if (missing.length) throw new AppError('cloud_consent_required', 403, {providers: missing});
  return {allowCloud: true, privacy: {mode: 'allowlist', allowedProviders: [...new Set([...cloud, ...targets.map(t => t.provider)])]}};
}
/** @param {any} raw @param {import('./config.mjs').Config} config */
export function parseTargets(raw, config) {
  if (!Array.isArray(raw) || raw.length < 1 || raw.length > 6) throw new AppError('invalid_targets');
  const targets = raw.map((t, i) => {
    if (!object(t)) throw new AppError('invalid_targets');
    const {provider, model} = checkedModel(t.provider, t.model);
    if (!config.localModels && isLocalProvider(provider)) throw new AppError('local_models_disabled', 403);
    return {id: 't' + (i + 1), provider, model};
  });
  if (new Set(targets.map(t => t.provider + ':' + t.model)).size !== targets.length) throw new AppError('duplicate_model');
  return targets;
}

/** @param {any} body @param {{config: import('./config.mjs').Config}} ctx */
export function parseRequest(body, {config}) {
  if (!object(body) || Object.keys(body).some(k => !FIELDS.has(k))) throw new AppError('invalid_request');
  if (typeof body.question !== 'string' || !body.question.trim()) throw new AppError('invalid_question');
  if (body.question.length > 20_000) throw new AppError('question_too_long', 413);
  const lang = choice(body.lang, ['tr', 'en'], 'tr', 'invalid_request');
  const mode = choice(body.mode, Object.keys(TASK_OF_MODE), 'genel', 'invalid_request');
  const strategy = choice(body.strategy, ['parallel', 'auto', 'sequential'], 'parallel', 'invalid_strategy');
  const policy = choice(body.policy, POLICIES, 'given-order', 'invalid_policy');
  if (body.policy !== undefined && strategy !== 'sequential') throw new AppError('policy_requires_sequential');
  const difficulty = choice(body.difficulty, ['auto', ...DIFFICULTIES], 'auto', 'invalid_difficulty');
  const task = choice(body.task, TASKS, TASK_OF_MODE[mode], 'invalid_task');
  const targets = parseTargets(body.targets, config);
  const localOnly = flag(body.localOnly, 'invalid_request'), retry = flag(body.retry, 'invalid_request'), recordEvaluation = flag(body.recordEvaluation, 'invalid_request');
  const history = body.history ?? [];
  if (!Array.isArray(history) || history.length > 200 || history.some(m => !object(m) || !['user', 'assistant'].includes(m.role) || typeof m.content !== 'string' || m.content.length > 200_000)) throw new AppError('invalid_history');
  const document = body.document ?? null;
  if (document !== null && (!object(document) || typeof document.name !== 'string' || document.name.length > 200 || typeof document.text !== 'string' || !document.text.trim() || document.text.length > 400_000)) throw new AppError('invalid_document');
  const check = body.check;
  if (check !== undefined && !object(check)) throw new AppError('invalid_check');
  const budgetUsd = body.budgetUsd ?? null;
  if (budgetUsd !== null && (typeof budgetUsd !== 'number' || !Number.isFinite(budgetUsd) || budgetUsd < 0 || budgetUsd > 1000)) throw new AppError('invalid_budget');
  if (recordEvaluation) {
    if (!check || !['number', 'exact-text'].includes(check.kind)) throw new AppError('evaluation_reference_required');
    if (strategy !== 'parallel' || retry || history.length || document) throw new AppError('evaluation_must_be_isolated');
    if (difficulty === 'auto') throw new AppError('evaluation_difficulty_required');
    if (targets.some(t => t.provider === 'custom')) throw new AppError('custom_evidence_unsupported');
  }
  let previous = null;
  if (body.previous !== undefined && body.previous !== null) {
    if (!object(body.previous)) throw new AppError('invalid_request');
    previous = checkedModel(body.previous.provider, body.previous.model);
  }
  return {
    question: body.question.trim(), history, document, lang, mode, strategy, policy, difficulty, task, targets, localOnly, retry, check, recordEvaluation, previous, budgetUsd,
    consent: consentFor(body.consent, targets, localOnly),
    maxTokens: integer(body.maxTokens, 16, 2048, 1024, 'invalid_limits'),
    timeoutMs: integer(body.timeoutMs, 1000, 120_000, 60_000, 'invalid_limits'),
    minAccuracyPercent: integer(body.minAccuracyPercent, 1, 100, 80, 'invalid_policy'),
    maxP95LatencyMs: integer(body.maxP95LatencyMs, 100, 120_000, 20_000, 'invalid_policy'),
    maxTargets: integer(body.maxTargets, 1, 6, 2, 'invalid_policy'),
  };
}
/** @typedef {ReturnType<typeof parseRequest>} ParsedRequest */

/** History and document as engine context blocks: newest turns first, always a gapless run.
 * @param {ParsedRequest} r @param {import('./config.mjs').Config} config */
function contextBlocks(r, config) {
  const ids = r.targets.map(t => t.id);
  /** @type {any[]} */
  const blocks = [];
  if (r.document) {
    const text = r.document.text.trim();
    for (let i = 0; i < DOC_CHUNKS && i * DOC_CHUNK < text.length; i++) {
      const part = text.slice(i * DOC_CHUNK, (i + 1) * DOC_CHUNK);
      if (part.trim()) blocks.push({id: 'doc' + i, text: `[${r.document.name} · ${i + 1}] ${part}`, required: false, priority: 100 - i, dependsOn: i ? ['doc' + (i - 1)] : [], allowedTargetIds: ids});
      else break;
    }
  }
  const recent = r.history.filter((/** @type {any} */ m) => m.content.trim()).slice(-HISTORY_BLOCKS);
  recent.forEach((/** @type {any} */ m, /** @type {number} */ i) => blocks.push({
    id: 'turn' + i, text: (m.role === 'user' ? 'User: ' : 'Assistant: ') + clip(m.content), required: false,
    priority: 50 - (recent.length - 1 - i), dependsOn: i < recent.length - 1 ? ['turn' + (i + 1)] : [], allowedTargetIds: ids,
  }));
  if (!blocks.length) return undefined;
  return {approveTransfer: true, inputBudgetTokens: 100_000, blocks,
    modelWindows: r.targets.map(t => ({targetId: t.id, contextTokens: contextWindow(config, t.provider, t.model)}))};
}

/**
 * Builds the engine input, runs the engine's own dry plan and, in automatic mode, walks from the
 * strictest evidence policy to weaker ones. Each step not used is reported with its reason.
 * @param {ParsedRequest} r
 * @param {{config: import('./config.mjs').Config, user: import('./store.mjs').UserRecord, uid: string, env: Record<string, string>, recovery: any[], nowMs: number}} ctx
 */
export function buildEngineRequest(r, {config, user, uid, env, recovery, nowMs}) {
  const instruct = r.recordEvaluation ? ANSWER_ONLY[r.lang][r.check.kind] : modePrompt(r.lang, r.mode);
  const prompt = instruct + '\n\n' + r.question;
  const hash = r.recordEvaluation ? caseHash(uid, r.question) : null;
  if (hash) assertNewCase(user, r.task, r.difficulty, hash, nowMs);
  // The user's saved limit always applies; a request can only tighten it.
  const budgets = [r.budgetUsd, user.budget.perRequestUsd].filter(b => b !== null);
  let context = contextBlocks(r, config), contextDropped = false;
  const pricing = pricingFor(config, user);
  const cloudCount = r.targets.filter(t => !isLocalProvider(t.provider)).length;
  /** @param {any} routing @param {boolean} retry */
  const input = (routing, retry) => ({
    prompt, targets: r.targets, mode: r.strategy === 'parallel' ? 'parallel' : 'fallback', ...r.consent, maxTokens: r.maxTokens, timeoutMs: r.timeoutMs,
    maxCloudCalls: Math.min(6, cloudCount * (retry ? 2 : 1)), circuitBreaker: {failureThreshold: 2}, pricing,
    ...(budgets.length ? {estimatedBudgetUsd: Math.min(...budgets)} : {}),
    ...(context ? {context} : {}), ...(r.check ? {check: r.check} : {}), ...(recovery.length ? {recovery} : {}),
    ...(retry ? {retry: {maxAttempts: 2, baseDelayMs: 400, maxDelayMs: 4000}} : {}), ...(routing ? {routing} : {}),
  });
  const attempt = (/** @type {any} */ routing, retry = r.retry) => {
    const plan = () => {
      const engineInput = input(routing, retry);
      return {engineInput, planned: planDetails(engineInput, env, {now: () => nowMs}).planned};
    };
    try { return plan(); } catch (error) {
      // The question alone fills the budget: send it without history or document, and report that.
      if (!context || safeCode(error) !== 'required_context_exceeds_budget') throw error;
      context = undefined;
      contextDropped = true;
      return plan();
    }
  };
  const day = utcDay(nowMs), hasCustom = r.targets.some(t => t.provider === 'custom');
  const tier = r.difficulty === 'auto' ? classifyDifficulty(r.question, r.task) : {difficulty: r.difficulty, source: 'caller_selected'};
  const perf = performanceEvidence(user, r.task, r.targets), timeline = evidenceTimeline(user, r.task, r.targets);
  const freshLabels = {evidenceTimeline: timeline, maxEvidenceAgeDays: config.evidenceMaxAgeDays, evidenceAsOf: day, minSamples: MIN_SAMPLES, minAccuracyPercent: r.minAccuracyPercent};
  const session = r.previous ? r.targets.find(t => t.provider === r.previous?.provider && t.model === r.previous?.model) : undefined;

  /** @param {string} policy */
  function routingFor(policy) {
    if (EVIDENCE_POLICIES.has(policy)) {
      if (hasCustom) throw new AppError('custom_evidence_unsupported');
      if (['observed-accuracy', 'accuracy-cost', 'difficulty-adaptive', 'adaptive-cascade', 'qualified-cost'].includes(policy) && !timeline.batches.length) throw new AppError('fresh_evidence_required');
      if (['observed-performance', 'recent-performance', 'qualified-cost'].includes(policy) && !perf.runs.length) throw new AppError('performance_evidence_required');
    }
    const base = {policy, task: r.task, ...(session && STICKY_POLICIES.has(policy) ? {session: {previousTargetId: session.id}} : {})};
    switch (policy) {
      case 'qualified-cost':
        // RC103 restriction kept: the user names the difficulty, the engine never guesses it here.
        if (r.difficulty === 'auto') throw new AppError('qualified_cost_requires_difficulty');
        return {...base, ...freshLabels, difficulty: r.difficulty, performanceEvidence: perf, performancePolicy: performancePolicy(nowMs), qualification: {maxP95LatencyMs: r.maxP95LatencyMs, maxTargets: r.maxTargets}};
      case 'adaptive-cascade':
        return {...base, ...freshLabels, difficulty: r.difficulty === 'auto' ? 'auto' : r.difficulty, cascade: {acceptance: 'qualified', maxTargets: r.maxTargets}};
      case 'difficulty-adaptive':
        return {...base, ...freshLabels, difficulty: tier.difficulty};
      case 'recent-performance':
        return {...base, performanceEvidence: perf, performancePolicy: performancePolicy(nowMs)};
      case 'observed-performance': {
        const latest = new Map();
        for (const run of perf.runs) for (const x of run.results) {
          if (x.latencyMs === null) continue;
          const key = x.provider + ':' + x.model, h = latest.get(key) ?? {provider: x.provider, model: x.model, complete: 0, latencies: []};
          h.latencies.push(x.latencyMs);
          if (x.outcome === 'complete') h.complete++;
          latest.set(key, h);
        }
        return {...base, minSamples: MIN_SAMPLES, history: [...latest.values()].map(h => {
          h.latencies.sort((/** @type {number} */ a, /** @type {number} */ b) => a - b);
          return {provider: h.provider, model: h.model, attempted: h.latencies.length, complete: h.complete, p95LatencyMs: h.latencies[Math.ceil(h.latencies.length * .95) - 1]};
        })};
      }
      case 'observed-accuracy':
      case 'accuracy-cost': {
        const configs = r.targets.map(t => ({id: t.provider, model: t.model, targetId: t.id}));
        const {profile} = freshEvidence(configs, timeline, r.task, tier.difficulty, config.evidenceMaxAgeDays, nowMs, MIN_SAMPLES, day);
        return {...base, minSamples: MIN_SAMPLES, accuracyProfile: profile, ...(policy === 'accuracy-cost' ? {minAccuracyPercent: r.minAccuracyPercent} : {})};
      }
      default: return base;
    }
  }
  /** @type {{policy: string, reason: string}[]} */
  const skipped = [];
  let built, usedPolicy = 'given-order', retryDisabled = false;
  if (r.strategy === 'parallel') built = attempt(undefined);
  else if (r.strategy === 'sequential') {
    usedPolicy = r.policy;
    if (r.retry && NO_RETRY_POLICIES.has(r.policy)) throw new AppError('retry_unsupported_for_policy');
    built = attempt(routingFor(r.policy));
  } else {
    for (const policy of ['qualified-cost', 'difficulty-adaptive', 'recent-performance', 'lowest-estimate']) {
      try {
        const candidate = attempt(routingFor(policy), NO_RETRY_POLICIES.has(policy) ? false : r.retry);
        const {decision} = /** @type {any} */ (candidate.planned.routing);
        // An ordering without one sufficiently measured model would only look like evidence.
        if (policy === 'difficulty-adaptive' && !decision.targets.some((/** @type {any} */ t) => t.status !== 'insufficient_evidence')) throw new AppError('insufficient_accuracy');
        if (policy === 'recent-performance' && !decision.targets.some((/** @type {any} */ t) => t.recent.sufficient)) throw new AppError('insufficient_recent');
        built = candidate;
        usedPolicy = policy;
        retryDisabled = r.retry && NO_RETRY_POLICIES.has(policy);
        break;
      } catch (error) {
        const code = safeCode(error);
        // Only missing evidence moves on to the next policy. Budget, consent, privacy and key errors stop here.
        if (policy === 'lowest-estimate' || !code || !['no_qualified_provider', 'fresh_evidence_required', 'performance_evidence_required', 'insufficient_accuracy', 'insufficient_recent',
          'qualified_cost_requires_difficulty', 'custom_evidence_unsupported'].includes(code)) throw error;
        skipped.push({policy, reason: code});
      }
    }
  }
  if (!built) throw new AppError('invalid_strategy');
  return {...built, usedPolicy, skipped, retryDisabled, tier, hash, contextDropped, clippedDocument: Boolean(r.document && r.document.text.trim().length > DOC_CHUNK * DOC_CHUNKS)};
}
/** @typedef {ReturnType<typeof buildEngineRequest>} BuiltRequest */

/** The environment object handed to the engine: only the keys these targets need.
 * @param {{provider: string}[]} targets @param {(provider: string) => string | null} keyFor @param {import('./store.mjs').UserRecord} user @param {import('./config.mjs').Config} config */
export function engineEnv(targets, keyFor, user, config) {
  /** @type {Record<string, string>} */
  const env = {};
  for (const {provider} of targets) {
    const info = providerInfo(provider);
    if (!info.keyEnv) continue;
    const key = keyFor(provider);
    if (!key) throw new AppError('missing_api_key', 400, {provider});
    env[info.keyEnv] = key;
    if (provider === 'custom') {
      // A user can only pick a host the operator listed; the engine then pins HTTPS and public addresses.
      if (!user.custom || !config.customHosts.includes(user.custom.host)) throw new AppError('custom_host_not_allowed', 403);
      env.SUMAI_CUSTOM_TRUSTED_HOST = user.custom.host;
      env.SUMAI_CUSTOM_ENDPOINT = `https://${user.custom.host}/v1/chat/completions`;
    }
  }
  return env;
}
