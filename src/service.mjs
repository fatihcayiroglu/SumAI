// @ts-check
import {createHmac, randomBytes} from 'node:crypto';
import {AppError} from './errors.mjs';
import {race, judge, judgePlanDetails, cloudFetch, readResponseBytes, parseStrictJson, containsCredential, isComplete, isTruncated, isLocalProvider, sumEstimates} from './engine.mjs';
import {parseRequest, buildEngineRequest, engineEnv, consentFor} from './request.mjs';
import {checkedModel, pricingFor, priceOf, providerInfo} from './catalog.mjs';
import {assertWithinDailyBudget, reserve, settle, utcDay} from './ledger.mjs';
import {observe, label} from './evidence.mjs';
import {digest} from './plan-store.mjs';
import {modePrompt, TASK_OF_MODE} from './prompts.mjs';

/** @typedef {{uid: string, body: any, signal: AbortSignal}} Call */
/**
 * @param {{config: import('./config.mjs').Config, store: import('./store.mjs').UserStore, vault: import('./vault.mjs').KeyVault,
 *   plans: ReturnType<typeof import('./plan-store.mjs').planStore>, cache: ReturnType<typeof import('./response-cache.mjs').responseCache>,
 *   incidents: ReturnType<typeof import('./incidents.mjs').incidentLog>, fetcher?: typeof fetch, now?: () => number}} deps
 */
export function chatService({config, store, vault, plans, cache, incidents, fetcher = fetch, now = Date.now}) {
  const processSecret = randomBytes(32);
  const operatorAllowed = (/** @type {string} */ uid) => config.operatorKeyUsers === 'all' || config.operatorKeyUsers.split(',').map(s => s.trim()).includes(uid);
  /** @param {string} uid @param {string} provider @returns {{key: string, source: 'user' | 'operator'} | null} */
  function keyOf(uid, provider) {
    const mine = vault.read(uid, provider);
    if (mine) return {key: mine, source: 'user'};
    const shared = operatorAllowed(uid) ? config.operatorKeys[providerInfo(provider).keyEnv ?? ''] : undefined;
    return shared ? {key: shared, source: 'operator'} : null;
  }
  // Swapping a key between plan and dispatch must invalidate the plan, without storing the key.
  const fingerprint = (/** @type {Record<string, string>} */ env) => createHmac('sha256', processSecret).update(JSON.stringify(Object.entries(env).sort())).digest('hex');

  /** @param {string} uid @param {any} body */
  function prepare(uid, body) {
    const nowMs = now(), user = store.get(uid);
    const request = parseRequest(body, {config});
    const env = engineEnv(request.targets, p => keyOf(uid, p)?.key ?? null, user, config);
    const built = buildEngineRequest(request, {config, user, uid, env, recovery: incidents.holds(uid, request.targets), nowMs});
    const day = utcDay(nowMs);
    assertWithinDailyBudget(user, day, built.planned.plannedEstimatedUsd);
    // The holds' clock moves; everything the user approves (order, limits, price, data) is bound.
    const approval = digest({kind: 'chat', uid, input: built.engineInput, targets: built.planned.targets, policy: built.usedPolicy, keys: fingerprint(env)});
    // Evidence grows with every answer, so the cache key leaves it out and keeps what was asked.
    const {routing: _evidence, recovery: _holds, pricing: _prices, ...asked} = built.engineInput;
    const cacheKey = digest({asked, strategy: request.strategy, policy: request.policy, difficulty: request.difficulty, task: request.task, keys: fingerprint(env)});
    return {request, env, built, day, nowMs, approval, cacheKey};
  }
  /** @param {ReturnType<typeof prepare>} p */
  function routingView({request, built}) {
    const {decision} = /** @type {any} */ (built.planned.routing);
    const model = (/** @type {string} */ id) => { const t = request.targets.find(x => x.id === id); return t ? {provider: t.provider, model: t.model} : null; };
    return {
      strategy: request.strategy, policy: request.strategy === 'parallel' ? null : built.usedPolicy, task: request.task,
      difficulty: decision?.difficulty ?? built.tier.difficulty, difficultySource: built.tier.source,
      order: built.planned.targets.map((/** @type {any} */ t) => ({provider: t.provider, model: t.model})),
      skippedPolicies: built.skipped, retryDisabled: built.retryDisabled, session: built.planned.session ? {kept: built.planned.session.kept} : null,
      evidence: decision ? {thresholdMet: decision.thresholdMet ?? null, minAccuracyPercent: decision.minAccuracyPercent ?? null, minSamples: decision.minSamples ?? decision.policy?.minSamples ?? null,
        targets: decision.targets.map((/** @type {any} */ t) => ({...model(t.targetId), status: t.status ?? (t.qualified ? 'meets_threshold' : 'not_qualified'), correct: t.correct ?? null,
          cases: decision.caseCount ?? null, interval95: t.observedAccuracyInterval95 ?? null, reasons: t.reasons ?? [],
          p95LatencyMs: t.recent?.p95LatencyMs ?? null, permitted: t.permitted ?? null}))} : null,
    };
  }
  /** @param {ReturnType<typeof prepare>} p */
  const contextView = ({built, request}) => {
    const c = built.planned.context;
    const omitted = c ? c.omittedBlocks.length : 0;
    return {used: Boolean(c), omittedTurns: c ? c.omittedBlocks.filter((/** @type {any} */ b) => b.id.startsWith('turn')).length : built.contextDropped ? request.history.length : 0,
      omittedDocumentParts: c ? c.omittedBlocks.filter((/** @type {any} */ b) => b.id.startsWith('doc')).length : 0, dropped: built.contextDropped, documentClipped: built.clippedDocument, complete: !built.contextDropped && !built.clippedDocument && omitted === 0};
  };
  /** Runs one billable operation: reserve, dispatch, settle, whatever happens in between.
   * @template T @param {string} uid @param {string} day @param {number | null} plannedUsd
   * @param {() => Promise<{value: T, calls: {observedUsd: number | null, reservedUsd: number | null}[]}>} work
   * @returns {Promise<T>} */
  async function billed(uid, day, plannedUsd, work) {
    const id = randomBytes(9).toString('base64url');
    reserve(store.get(uid), day, id, plannedUsd);
    try { await store.save(uid); } catch (e) {
      // Nothing was sent yet, so the reservation is simply undone.
      delete store.get(uid).ledger[day]?.reserved[id];
      throw e;
    }
    /** @type {{observedUsd: number | null, reservedUsd: number | null}[]} */
    let calls = plannedUsd === 0 ? [] : [{observedUsd: null, reservedUsd: plannedUsd}];
    try {
      const done = await work();
      calls = done.calls;
      return done.value;
    } finally {
      settle(store.get(uid), day, id, calls);
      // The answer is already paid for; a failed write is retried by the next save.
      await store.save(uid).catch(() => console.error(JSON.stringify({event: 'store_write_failed'})));
    }
  }
  const sourceOf = (/** @type {string} */ uid, /** @type {string} */ provider) => isLocalProvider(provider) ? 'local' : keyOf(uid, provider)?.source ?? null;

  return {
    keyOf,
    /** Dry run: validates, prices and orders. Contacts nobody. @param {string} uid @param {any} body */
    plan(uid, body) {
      const p = prepare(uid, body), {planned} = p.built;
      return {
        ...plans.issue(uid, p.approval), cached: !p.request.recordEvaluation && cache.get(uid, p.cacheKey) !== null,
        estimatedUsd: planned.plannedEstimatedUsd, cloudCalls: planned.plannedCloudCalls, reservedOutputTokens: planned.limits.reservedOutputTokens,
        targets: planned.targets.map((/** @type {any} */ t) => ({provider: t.provider, model: t.model, estimatedUsd: t.estimatedUsd, keySource: sourceOf(uid, t.provider)})),
        routing: routingView(p), context: contextView(p),
      };
    },
    /** @param {Call} call */
    async execute({uid, body, signal}) {
      const p = prepare(uid, body), {request, built, env, day, nowMs} = p;
      plans.redeem(uid, body.planId, p.approval);
      if (!request.recordEvaluation) {
        const hit = cache.get(uid, p.cacheKey);
        if (hit) return {...hit, cached: true, cost: {...hit.cost, observedUsd: 0, estimatedUsd: 0}};
      }
      const plannedUsd = built.planned.plannedEstimatedUsd;
      const report = await billed(uid, day, plannedUsd, async () => {
        /** @type {any} */
        const value = await race(built.engineInput, /** @type {any} */ ({env, fetcher, now: () => nowMs, signal}));
        const calls = value.results.filter((/** @type {any} */ r) => r.status !== 'not_called' && !isLocalProvider(r.provider)).map((/** @type {any} */ r) => {
          const estimate = value.budget.perProviderEstimates.find((/** @type {any} */ e) => e.targetId === r.targetId);
          return {observedUsd: value.budget.observedByTarget.find((/** @type {any} */ o) => o.targetId === r.targetId)?.estimatedUsd ?? null, reservedUsd: estimate.worstCaseUsd ?? estimate.estimatedUsd};
        });
        return {value, calls};
      });
      incidents.record(uid, report.results);
      const user = store.get(uid);
      observe(user, request.task, report, nowMs);
      const labels = request.recordEvaluation && built.hash && !signal.aborted
        ? label(user, {task: request.task, difficulty: request.difficulty, hash: built.hash, prompt: request.question, reference: request.check, targets: request.targets, report, nowMs}) : null;
      user.totalChats++;
      await store.save(uid);
      const winner = report.results.find((/** @type {any} */ r) => r.targetId === report.provisionalTargetId) ?? null;
      const diagnostics = new Map(report.diagnostics.map((/** @type {any} */ d) => [d.targetId, d]));
      const out = {
        status: winner ? 'ok' : report.status === 'failed' ? 'failed' : 'no_complete_answer',
        cached: false, answer: winner ? {provider: winner.provider, model: winner.model, text: winner.text} : null,
        selection: winner ? (request.strategy === 'parallel' ? (report.results.length > 1 ? 'fastest_complete' : 'only_model') : 'first_complete_in_order') : null,
        verification: {requested: Boolean(request.check), status: report.verificationStatus},
        results: report.results.map((/** @type {any} */ r) => {
          const d = diagnostics.get(r.targetId), cost = report.budget.observedByTarget.find((/** @type {any} */ o) => o.targetId === r.targetId);
          const estimate = report.budget.perProviderEstimates.find((/** @type {any} */ e) => e.targetId === r.targetId);
          return {
            provider: r.provider, model: r.model, status: r.status, text: r.text ?? null, latencyMs: r.latencyMs ?? null, attempts: r.attempts ?? (r.status === 'not_called' ? 0 : 1),
            completion: r.status === 'ok' ? (isComplete(r) ? 'complete' : isTruncated(r) ? 'truncated' : 'unknown') : null,
            reason: r.reason ?? null, error: r.error ?? null, errorCategory: r.errorCategory ?? null, retryAfterSeconds: r.retryAfterSeconds ?? null,
            verified: r.verification?.passed ?? null, inputTokens: r.usage?.inputTokens ?? null, outputTokens: r.usage?.outputTokens ?? null, reasoningTokens: r.usage?.reasoningTokens ?? r.usage?.thoughtTokens ?? null,
            local: isLocalProvider(r.provider), estimatedUsd: r.status === 'not_called' ? 0 : estimate?.estimatedUsd ?? null,
            observedUsd: isLocalProvider(r.provider) || r.status === 'not_called' ? 0 : cost?.estimatedUsd ?? null, costUnknownReason: cost?.reason ?? null,
            // Shared wording only. It is shown as similarity, never as a sign of correctness.
            similarTo: (d?.lexicalSimilarity ?? []).filter((/** @type {any} */ x) => x.tokenJaccard !== null).map((/** @type {any} */ x) => {
              const other = report.diagnostics.find((/** @type {any} */ o) => o.candidateId === x.candidateId);
              return {provider: other.provider, model: other.model, similarity: x.tokenJaccard};
            }),
          };
        }),
        cost: {estimatedUsd: plannedUsd, observedUsd: report.budget.observedEstimatedUsd, cloudCalls: report.budget.attemptedCloudCalls},
        routing: routingView(p), context: contextView(p), labels,
      };
      if (winner && !request.recordEvaluation) cache.set(uid, p.cacheKey, out);
      return out;
    },

    /** Advisory comparison by a model from a different provider. @param {string} uid @param {any} body */
    judgePrepare(uid, body) {
      if (body === null || typeof body !== 'object' || typeof body.question !== 'string' || !Array.isArray(body.candidates)) throw new AppError('invalid_judge_input');
      const nowMs = now(), user = store.get(uid), {provider, model} = checkedModel(body.judge?.provider, body.judge?.model);
      if (!config.localModels && isLocalProvider(provider)) throw new AppError('local_models_disabled', 403);
      const consent = consentFor(body.consent, [{provider}], body.localOnly === true), cloud = consent.allowCloud;
      const env = engineEnv([{provider}], p => keyOf(uid, p)?.key ?? null, user, config);
      const price = cloud ? priceOf(pricingFor(config, user), provider, model, nowMs) : null;
      if (cloud && !price) throw new AppError('missing_price_estimate');
      const limits = [user.budget.perRequestUsd, typeof body.budgetUsd === 'number' ? body.budgetUsd : null].filter(x => x !== null);
      const input = {
        prompt: body.question, judge: {provider, model}, approveCandidateTransfer: true, allowCloud: cloud, maxTokens: 2048, timeoutMs: 90_000, privacy: consent.privacy,
        candidates: body.candidates.slice(0, 7).map((/** @type {any} */ c, /** @type {number} */ i) => ({label: 'R' + (i + 1), text: c?.text, provider: c?.provider, model: c?.model})),
        ...(price ? {estimatedBudgetUsd: limits.length ? Math.min(...limits) : 1000, rate: {inputUsdPerMillion: price.rates.inputUsdPerMillion, outputUsdPerMillion: price.rates.outputUsdPerMillion}} : {}),
      };
      const {planned} = judgePlanDetails(input, env), day = utcDay(nowMs), plannedUsd = planned.plannedEstimatedUsd;
      assertWithinDailyBudget(user, day, plannedUsd);
      return {input, env, day, plannedUsd, approval: digest({kind: 'judge', uid, input, keys: fingerprint(env)})};
    },
    /** @param {string} uid @param {any} body */
    judgePlan(uid, body) {
      const p = this.judgePrepare(uid, body);
      return {...plans.issue(uid, p.approval), estimatedUsd: p.plannedUsd, cloudCalls: p.input.allowCloud ? 1 : 0};
    },
    /** @param {Call} call */
    async judge({uid, body}) {
      const {input, env, day, plannedUsd, approval} = this.judgePrepare(uid, body);
      plans.redeem(uid, body.planId, approval);
      const verdict = await billed(uid, day, plannedUsd, async () => {
        /** @type {any} */
        const value = await judge(input, {env, fetcher});
        return {value, calls: input.allowCloud ? [{observedUsd: value.budget.observedEstimatedUsd, reservedUsd: plannedUsd}] : []};
      });
      const preferred = verdict.verdict?.preferredLabel ?? null, chosen = input.candidates.find((/** @type {any} */ c) => c.label === preferred);
      return {status: verdict.status, reason: verdict.reason ?? null, judge: input.judge, preferred: chosen ? {provider: chosen.provider, model: chosen.model} : null,
        rationale: verdict.verdict?.rationale ?? null, synthesis: verdict.verdict?.synthesis ?? null, labels: input.candidates.map((/** @type {any} */ c) => ({label: c.label, provider: c.provider, model: c.model})),
        latencyMs: verdict.latencyMs, cost: {estimatedUsd: plannedUsd, observedUsd: input.allowCloud ? verdict.budget.observedEstimatedUsd : 0}};
    },

    /** Image analysis over the engine's pinned Gemini transport. RC103 itself is text only.
     * @param {string} uid @param {any} body @param {{sha256: string, mimeType: string, bytes: number}} image */
    imagePrepare(uid, body, image) {
      const user = store.get(uid), nowMs = now(), {provider, model} = checkedModel('gemini', body.model);
      const consent = consentFor(body.consent, [{provider}], body.localOnly === true);
      if (typeof body.question !== 'string' || !body.question.trim() || body.question.length > 8000) throw new AppError('invalid_question');
      const lang = body.lang === 'en' ? 'en' : 'tr', mode = Object.hasOwn(TASK_OF_MODE, body.mode ?? '') ? body.mode : 'genel';
      const env = engineEnv([{provider}], p => keyOf(uid, p)?.key ?? null, user, config);
      // Image tokens cannot be bounded in advance here, so a set budget refuses instead of guessing.
      if (user.budget.perRequestUsd !== null || user.budget.dailyUsd !== null || (body.budgetUsd ?? null) !== null) throw new AppError('image_cost_unknown');
      const prompt = modePrompt(lang, mode) + '\n\n' + body.question.trim();
      if (containsCredential(prompt, Object.values(env))) throw new AppError('credential_in_input');
      const held = incidents.holds(uid, [{provider}]);
      if (held.length) throw new AppError('provider_on_hold', 503, {provider, untilMs: held[0].untilMs});
      return {model, env, prompt, nowMs, day: utcDay(nowMs), image, approval: digest({kind: 'image', uid, model, prompt, consent, image, keys: fingerprint(env)})};
    },
    /** @param {string} uid @param {any} body @param {any} image */
    imagePlan(uid, body, image) {
      const p = this.imagePrepare(uid, body, image);
      return {...plans.issue(uid, p.approval), estimatedUsd: null, cloudCalls: 1};
    },
    /** @param {Call & {image: {sha256: string, mimeType: string, bytes: number}, data: Buffer}} call */
    async image({uid, body, image, data, signal}) {
      const p = this.imagePrepare(uid, body, image);
      plans.redeem(uid, body.planId, p.approval);
      const key = p.env.GEMINI_API_KEY, started = performance.now();
      return billed(uid, p.day, null, /** @returns {Promise<{value: any, calls: {observedUsd: number | null, reservedUsd: number | null}[]}>} */ async () => {
        const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(p.model)}:generateContent`;
        const options = {method: 'POST', headers: {'Content-Type': 'application/json', 'x-goog-api-key': key}, signal,
          body: JSON.stringify({contents: [{role: 'user', parts: [{inlineData: {mimeType: image.mimeType, data: data.toString('base64')}}, {text: p.prompt}]}], generationConfig: {maxOutputTokens: 2048}})};
        let error = 'request_failed', category = 'transport_or_response_error', retryAfterSeconds = null;
        try {
          const response = fetcher === fetch ? await cloudFetch('gemini', url, options) : await fetcher(url, options);
          if (!response.ok) {
            error = 'http_' + response.status;
            category = response.status === 429 ? 'rate_limit_or_quota' : [401, 403].includes(response.status) ? 'authentication_or_permission' : response.status >= 500 ? 'provider_server_error' : 'request_rejected';
            const hint = Number(response.headers.get('retry-after'));
            retryAfterSeconds = Number.isSafeInteger(hint) && hint > 0 && hint <= 604_800 ? hint : null;
            void response.body?.cancel().catch(() => {});
          } else {
            const reply = parseStrictJson(new TextDecoder('utf-8', {fatal: true}).decode(await readResponseBytes(response, signal)));
            const candidate = reply?.candidates?.[0];
            const text = Array.isArray(candidate?.content?.parts) ? candidate.content.parts.filter((/** @type {any} */ x) => !x?.thought && typeof x?.text === 'string').map((/** @type {any} */ x) => x.text).join('\n') : '';
            if (!text.trim()) error = 'no_text_response';
            else if (containsCredential(text, [key])) { error = 'credential_echo'; category = 'security_rejection'; }
            else {
              const u = reply.usageMetadata, inputTokens = Number.isSafeInteger(u?.promptTokenCount) ? u.promptTokenCount : null;
              const outputTokens = Number.isSafeInteger(u?.candidatesTokenCount) ? u.candidatesTokenCount + (Number.isSafeInteger(u?.thoughtsTokenCount) ? u.thoughtsTokenCount : 0) : null;
              const price = priceOf(pricingFor(config, store.get(uid)), 'gemini', p.model, p.nowMs);
              const observedUsd = price && inputTokens !== null && outputTokens !== null ? sumEstimates([inputTokens * price.rates.inputUsdPerMillion / 1e6, outputTokens * price.rates.outputUsdPerMillion / 1e6]).value : null;
              incidents.record(uid, [{provider: 'gemini', status: 'ok'}]);
              return {value: {status: 'ok', answer: {provider: 'gemini', model: p.model, text}, completion: candidate.finishReason === 'STOP' ? 'complete' : 'truncated',
                latencyMs: Math.round(performance.now() - started), inputTokens, outputTokens, cost: {estimatedUsd: null, observedUsd, cloudCalls: 1}}, calls: [{observedUsd, reservedUsd: null}]};
            }
          }
        } catch { if (signal.aborted) { error = 'cancelled'; category = 'cancelled'; } }
        incidents.record(uid, [{provider: 'gemini', status: 'error', error, errorCategory: category, retryAfterSeconds}]);
        return {value: {status: 'failed', answer: null, provider: 'gemini', model: p.model, error, errorCategory: category, retryAfterSeconds, latencyMs: Math.round(performance.now() - started),
          cost: {estimatedUsd: null, observedUsd: null, cloudCalls: 1}}, calls: [{observedUsd: null, reservedUsd: null}]};
      });
    },
  };
}
