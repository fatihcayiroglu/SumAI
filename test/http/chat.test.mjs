import {test} from 'node:test';
import assert from 'node:assert/strict';
import {startServer, reply, json, target, consent} from '../helpers/server.mjs';

const all = {question: 'Merhaba, nasılsın?', targets: [target.gemini, target.openai, target.ollama], consent: consent('openai', 'gemini')};
const open = async (t, options, uid = 'ayse') => { const s = await startServer(options); t.after(() => s.close()); return {s, c: await s.client(uid).keys('openai', 'gemini', 'anthropic', 'deepseek')}; };

test('parallel run contacts every model once and reports tokens, latency and both costs', async t => {
  const {s, c} = await open(t);
  const r = await c.chat(all);
  assert.equal(r.status, 200);
  assert.deepEqual(s.calls.map(x => x.provider).sort(), ['gemini', 'ollama', 'openai']);
  assert.equal(r.body.selection, 'fastest_complete');
  const openai = r.body.results.find(x => x.provider === 'openai');
  assert.equal(openai.inputTokens, 100);
  assert.equal(openai.outputTokens, 20);
  assert.ok(openai.observedUsd > 0 && openai.observedUsd < openai.estimatedUsd);
  assert.equal(r.body.results.find(x => x.provider === 'ollama').observedUsd, 0);
  assert.equal(r.plan.body.estimatedUsd, r.body.cost.estimatedUsd);
  const me = (await c.get('/api/me')).body;
  assert.ok(Math.abs(me.spentTodayUsd - r.body.cost.observedUsd) < 1e-9);
  assert.equal(me.usageToday.calls, 2);
});
test('a dry plan contacts nobody', async t => {
  const {s, c} = await open(t);
  assert.equal((await c.post('/api/plan', all)).status, 200);
  assert.equal(s.calls.length, 0);
});
test('sequential fallback moves on after a failure, stops at the first complete answer and explains it', async t => {
  const {s, c} = await open(t, {handler: x => x.provider === 'gemini' ? json({error: {message: 'secret provider detail'}}, 500) : reply(x.provider, 'tamam')});
  const r = await c.chat({...all, strategy: 'sequential'});
  assert.deepEqual(s.calls.map(x => x.provider), ['gemini', 'openai']);
  assert.equal(r.body.answer.provider, 'openai');
  const [first, , last] = r.body.results;
  assert.equal(first.errorCategory, 'provider_server_error');
  assert.equal(last.status, 'not_called');
  assert.equal(last.reason, 'fallback_complete');
  assert.ok(!r.text.includes('secret provider detail'));
});
test('fallback also moves on when an answer is cut off', async t => {
  const {c} = await open(t, {handler: x => x.provider === 'gemini' ? reply('gemini', 'yarım', {finish: 'MAX_TOKENS'}) : reply(x.provider, 'tam')});
  const r = await c.chat({...all, strategy: 'sequential'});
  assert.equal(r.body.results[0].completion, 'truncated');
  assert.equal(r.body.answer.provider, 'openai');
});
test('automatic routing without evidence says so and falls back to the lowest estimate', async t => {
  const {s, c} = await open(t);
  const r = await c.chat({...all, strategy: 'auto', difficulty: 'simple'});
  assert.equal(r.body.routing.policy, 'lowest-estimate');
  assert.deepEqual(r.body.routing.skippedPolicies.map(x => [x.policy, x.reason]), [['qualified-cost', 'fresh_evidence_required'], ['difficulty-adaptive', 'fresh_evidence_required'], ['recent-performance', 'performance_evidence_required']]);
  assert.equal(r.body.answer.provider, 'ollama');
  assert.equal(s.calls.length, 1);
});
test('RC103 restrictions stay in force', async t => {
  const {s, c} = await open(t);
  const code = async body => (await c.post('/api/plan', {...all, ...body})).body.error;
  assert.equal(await code({policy: 'qualified-cost'}), 'policy_requires_sequential');
  assert.equal(await code({strategy: 'sequential', policy: 'qualified-cost', difficulty: 'simple'}), 'fresh_evidence_required');
  assert.equal(await code({strategy: 'sequential', policy: 'qualified-cost', retry: true}), 'retry_unsupported_for_policy');
  assert.equal(await code({strategy: 'sequential', policy: 'given-order', targets: [target.openai, target.openai]}), 'duplicate_model');
  assert.equal(await code({maxTokens: 5000}), 'invalid_limits');
  assert.equal(await code({userId: 'baskasi'}), 'invalid_request');
  assert.equal(s.calls.length, 0);
});

/** Labels n arithmetic questions; `right` decides which provider answers correctly. */
async function evaluate(c, s, n, right, targets = [target.gemini, target.openai]) {
  s.state.handler = x => reply(x.provider, right(x.provider) ? '42' : '7');
  for (let i = 0; i < n; i++) {
    const r = await c.chat({question: `Soru ${i}: 42 yaz`, targets, consent: all.consent, task: 'math', difficulty: 'simple', recordEvaluation: true, check: {kind: 'number', expected: 42}});
    assert.equal(r.status, 200, r.text);
    assert.equal(r.body.labels.length, targets.length);
  }
}
test('measured accuracy, not speed or length, orders the models', async t => {
  const {s, c} = await open(t);
  await evaluate(c, s, 9, p => p === 'openai');
  let e = (await c.get('/api/evidence')).body.accuracy;
  assert.ok(e.every(x => !x.sufficient && x.interval95 === null));
  s.state.handler = x => reply(x.provider, x.provider === 'openai' ? '42' : '7');
  const last = {question: 'Son soru: 42 yaz', targets: [target.gemini, target.openai], consent: all.consent, task: 'math', difficulty: 'simple', recordEvaluation: true, check: {kind: 'number', expected: 42}};
  assert.equal((await c.chat(last)).status, 200);
  assert.equal((await c.chat(last)).body.error, 'duplicate_case');
  e = (await c.get('/api/evidence')).body.accuracy;
  const openai = e.find(x => x.provider === 'openai'), gemini = e.find(x => x.provider === 'gemini');
  assert.equal(openai.correct, 10);
  // Wilson 95% for 10/10 has a lower end near 0.722 — never "100% accurate".
  assert.ok(openai.interval95.lower > .72 && openai.interval95.lower < .723);
  assert.equal(gemini.correct, 0);
  s.state.handler = x => reply(x.provider, 'Uzun '.repeat(x.provider === 'gemini' ? 200 : 1));
  const r = await c.chat({question: '6 kere 7?', targets: [target.gemini, target.openai], consent: all.consent, task: 'math', difficulty: 'simple', strategy: 'sequential', policy: 'observed-accuracy'});
  assert.equal(r.body.answer.provider, 'openai');
});
test('qualified-cost calls nobody while evidence is incomplete, then picks the cheapest proven model', async t => {
  let clock = Date.parse('2026-12-28T10:00:00Z');
  const {s, c} = await open(t, {now: () => clock});
  const ask = {question: '6 kere 7 kaç?', targets: [target.gemini, target.openai], consent: all.consent, task: 'math', difficulty: 'simple', strategy: 'sequential', policy: 'qualified-cost', minAccuracyPercent: 70};
  await evaluate(c, s, 12, () => true);
  const before = s.calls.length;
  const refused = await c.chat(ask);
  assert.equal(refused.body.error, 'no_qualified_provider', refused.text);
  assert.equal(s.calls.length, before);
  // A second dated window provides the baseline RC103 requires.
  clock += 9 * 86_400_000;
  await c.keys('openai', 'gemini'); // memory-only keys expire after 12 hours
  s.state.handler = x => reply(x.provider, '42');
  for (let i = 0; i < 12; i++) assert.equal((await c.chat({question: `yeni ${i}: 42`, targets: ask.targets, consent: all.consent, task: 'math', difficulty: 'simple', recordEvaluation: true, check: {kind: 'number', expected: 42}})).status, 200);
  const done = await c.chat(ask);
  assert.equal(done.status, 200, done.text);
  const cheapest = [...done.plan.body.targets].sort((a, b) => a.estimatedUsd - b.estimatedUsd)[0];
  assert.equal(done.body.answer.provider, cheapest.provider);
  assert.ok(done.body.routing.evidence.targets.every(x => x.interval95));
  assert.equal((await c.chat({...ask, strategy: 'auto', policy: undefined, question: 'başka soru'})).body.routing.policy, 'qualified-cost');
  assert.equal((await c.post('/api/plan', {...ask, difficulty: 'auto'})).body.error, 'qualified_cost_requires_difficulty');
  assert.equal((await c.post('/api/plan', {...ask, retry: true})).body.error, 'retry_unsupported_for_policy');
});
test('performance drops are reported from dated windows', async t => {
  let clock = Date.parse('2026-12-29T10:00:00Z');
  const {s, c} = await open(t, {now: () => clock});
  const one = i => ({question: 'soru ' + i, targets: [target.openai], consent: consent('openai')});
  for (let i = 0; i < 20; i++) assert.equal((await c.chat(one(i))).status, 200);
  clock += 10 * 86_400_000;
  assert.equal((await c.chat(one(99))).body.error, 'missing_api_key', 'memory-only keys expire after 12 hours');
  await c.keys('openai');
  s.state.handler = x => reply(x.provider, 'yarım', {finish: 'length'});
  for (let i = 0; i < 20; i++) await c.chat(one(100 + i));
  const row = (await c.get('/api/evidence')).body.performance.find(x => x.provider === 'openai');
  assert.equal(row.completionDropDetected, true);
});
test('session routing keeps the previous model', async t => {
  const {c} = await open(t);
  const r = await c.chat({...all, strategy: 'sequential', policy: 'given-order', previous: target.openai});
  assert.equal(r.body.answer.provider, 'openai');
  assert.equal(r.body.routing.session.kept, true);
});
test('identical requests are answered from the user\'s own cache without a new call', async t => {
  const {s, c} = await open(t);
  await c.chat(all);
  const n = s.calls.length, again = await c.chat(all);
  assert.equal(again.plan.body.cached, true);
  assert.equal(again.body.cached, true);
  assert.equal(again.body.cost.observedUsd, 0);
  assert.equal(s.calls.length, n);
});
test('history and documents are sent only as far as they fit, and cuts are reported', async t => {
  const {s, c} = await open(t);
  const history = Array.from({length: 60}, (_, i) => ({role: i % 2 ? 'assistant' : 'user', content: `mesaj-${i} ` + 'x'.repeat(5000)}));
  const r = await c.chat({...all, targets: [target.ollama], consent: undefined, history, document: {name: 'rapor.pdf', text: 'belge '.repeat(10_000)}});
  assert.equal(r.status, 200, r.text);
  assert.ok(r.body.context.omittedTurns > 0 || r.body.context.omittedDocumentParts > 0);
  assert.equal(r.body.context.documentClipped, true);
  assert.equal(r.body.context.complete, false);
  assert.ok(s.calls[0].text.length < 60_000);
});
test('budgets: request limit, daily limit, unknown prices and uncertain bills', async t => {
  const {s, c} = await open(t);
  assert.equal((await c.put('/api/settings', {budget: {perRequestUsd: 0.000001, dailyUsd: null}})).status, 200);
  assert.equal((await c.chat(all)).body.error, 'estimated_budget_exceeded');
  assert.equal((await c.chat({...all, budgetUsd: 5})).body.error, 'estimated_budget_exceeded', 'a request cannot raise the saved limit');
  assert.equal((await c.put('/api/settings', {budget: {perRequestUsd: null, dailyUsd: 0.004}})).status, 200);
  assert.equal((await c.chat({...all, targets: [{provider: 'openai', model: 'bilinmeyen-model'}]})).body.error, 'missing_price_estimate');
  assert.equal(s.calls.length, 0);
  // The provider fails, so the bill is unknown: the full estimate counts against the limit.
  s.state.handler = () => json({}, 500);
  const first = await c.chat(all);
  assert.equal(first.body.status, 'failed');
  const me = (await c.get('/api/me')).body;
  assert.ok(Math.abs(me.spentTodayUsd - first.plan.body.estimatedUsd) < 1e-9);
  assert.equal(me.usageToday.uncertainCalls, 2);
  s.state.handler = x => reply(x.provider, 'tamam');
  const second = await c.chat({...all, question: 'ikinci'});
  assert.equal(second.status, 402);
  assert.equal(second.body.error, 'daily_budget_exceeded');
});
test('parallel requests cannot overshoot the daily limit together', async t => {
  let release;
  const gate = new Promise(r => { release = r; });
  const {s, c} = await open(t, {handler: async x => { await gate; return reply(x.provider, 'ok'); }});
  await c.put('/api/settings', {budget: {perRequestUsd: null, dailyUsd: 0.004}});
  const body = i => ({...all, question: 'eşzamanlı ' + i}), plans = [];
  for (let i = 0; i < 3; i++) plans.push(await c.post('/api/plan', body(i)));
  assert.ok(plans.every(p => p.status === 200));
  const runs = plans.map((p, i) => c.post('/api/chat', {...body(i), planId: p.body.planId}));
  await new Promise(r => setTimeout(r, 200));
  release();
  const statuses = (await Promise.all(runs)).map(r => r.status).sort();
  assert.deepEqual(statuses, [200, 402, 402]);
  assert.equal(s.calls.filter(x => x.provider === 'openai').length, 1);
});
test('a rate-limited provider is not contacted again during its hold', async t => {
  const {s, c} = await open(t, {handler: x => x.provider === 'gemini' ? json({}, 429, {'retry-after': '30'}) : reply(x.provider, 'ok')});
  const first = await c.chat({...all, strategy: 'sequential'});
  assert.equal(first.body.results[0].retryAfterSeconds, 30);
  const n = s.calls.length;
  const second = await c.chat({...all, strategy: 'sequential', question: 'tekrar'});
  assert.equal(second.body.answer.provider, 'openai');
  assert.ok(!s.calls.slice(n).some(x => x.provider === 'gemini'));
});
test('timeouts and disconnects end the provider calls and still settle the budget', async t => {
  const hang = x => new Promise((_, reject) => x.signal.addEventListener('abort', () => reject(x.signal.reason), {once: true}));
  const {s, c} = await open(t, {handler: hang});
  const slow = await c.chat({...all, targets: [target.openai], timeoutMs: 1000});
  assert.equal(slow.body.results[0].error, 'timeout');
  const body = {...all, question: 'bağlantı koptu', targets: [target.gemini]}, plan = await c.post('/api/plan', body), {token} = await import('../helpers/server.mjs');
  const gone = new AbortController(), pending = fetch(s.base + '/api/chat', {method: 'POST', signal: gone.signal, headers: {Authorization: 'Bearer ' + token('ayse'), 'Content-Type': 'application/json'}, body: JSON.stringify({...body, planId: plan.body.planId})});
  while (!s.calls.some(x => x.provider === 'gemini')) await new Promise(r => setTimeout(r, 5));
  gone.abort();
  await assert.rejects(pending);
  await new Promise(r => setTimeout(r, 100));
  assert.equal(s.calls.at(-1).signal.aborted, true);
  const me = (await c.get('/api/me')).body;
  assert.equal(me.usageToday.uncertainCalls, 2);
});
test('independent review needs another provider, consent and its own plan', async t => {
  const {s, c} = await open(t);
  const candidates = [{text: 'bir', ...target.openai}, {text: 'iki', ...target.gemini}];
  const body = {question: 'Hangisi?', judge: target.deepseek, candidates, consent: consent('deepseek')};
  assert.equal((await c.post('/api/judge/plan', {...body, consent: undefined})).body.error, 'cloud_consent_required');
  assert.equal((await c.post('/api/judge/plan', {...body, judge: {provider: 'openai', model: 'gpt-6.2-sol'}, consent: consent('openai')})).status, 400);
  assert.equal(s.calls.length, 0);
  s.state.handler = x => reply(x.provider, JSON.stringify({preferredLabel: 'R2', rationale: 'R2 daha açık.', synthesis: 'Ortak cevap'}));
  const plan = await c.post('/api/judge/plan', body);
  assert.equal(plan.status, 200, plan.text);
  const r = await c.post('/api/judge', {...body, planId: plan.body.planId});
  assert.equal(r.status, 200, r.text);
  assert.deepEqual(r.body.preferred, target.gemini, r.text);
  assert.equal(s.calls.length, 1);
  assert.equal((await c.post('/api/judge', {...body, planId: plan.body.planId})).body.error, 'plan_invalid');
  assert.ok((await c.get('/api/me')).body.spentTodayUsd > 0);
});
test('votes are stored per model and never become accuracy evidence', async t => {
  const {c} = await open(t);
  await c.post('/api/vote', {...target.openai, vote: 1});
  const r = await c.post('/api/vote', {...target.openai, vote: -1, previous: 1});
  assert.deepEqual(r.body.votes, {'openai:gpt-6-luna': {up: 0, down: 1}});
  assert.deepEqual((await c.get('/api/evidence')).body.accuracy, []);
});
