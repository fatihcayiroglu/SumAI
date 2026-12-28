// @ts-check
// Turns what this server has observed for one user into the dated evidence RC103 needs.
// Accuracy comes only from cases with a reference answer. Votes, answer length and word
// counts never enter it. Latency and completion are recorded as metadata without texts.
import {createHmac, randomBytes} from 'node:crypto';
import {AppError} from './errors.mjs';
import {evaluate, recordPerformance, wilsonInterval95, performanceWindow} from './engine.mjs';

export const TASKS = ['general', 'code', 'math', 'writing', 'analysis'];
export const MIN_SAMPLES = 10;
const MAX_RUNS = 400, MAX_CASES_PER_BATCH = 200, MAX_BATCHES_PER_TASK = 24, RETAIN_DAYS = 31, DAY = 86_400_000;
/** @typedef {{id: string, provider: string, model: string}} Target */
const sameModel = (/** @type {{provider: string, model: string}} */ a, /** @type {{provider: string, model: string}} */ b) => a.provider === b.provider && a.model === b.model;

/** @param {number} nowMs */
export const performancePolicy = nowMs => ({asOf: new Date(nowMs).toISOString().slice(0, 10), recentDays: 7, baselineDays: 21, minSamples: MIN_SAMPLES,
  preferredCompletionPercent: 70, completionDropPoints: 15, latencyIncreasePercent: 50, minLatencyIncreaseMs: 500});

/** @param {import('./store.mjs').UserRecord} user @param {string} task @param {any} report @param {number} nowMs */
export function observe(user, task, report, nowMs) {
  // A cancelled call says nothing about the model, and a custom endpoint has no stable identity.
  const rows = report.results.filter((/** @type {any} */ r) => r.provider !== 'custom' && r.status !== 'not_called' && r.error !== 'cancelled');
  if (!rows.length) return;
  const {observation} = recordPerformance({runId: 'r' + randomBytes(10).toString('hex'), observedOn: new Date(nowMs).toISOString().slice(0, 10), report: {results: rows}}, {}, {now: () => nowMs});
  user.performance.push({task, ...observation});
  const oldest = nowMs - RETAIN_DAYS * DAY;
  user.performance = user.performance.filter(r => Date.parse(r.observedOn) >= oldest).slice(-MAX_RUNS);
}
/** @param {import('./store.mjs').UserRecord} user @param {string} task @param {Target[]} targets */
export function performanceEvidence(user, task, targets) {
  const runs = user.performance.filter(r => r.task === task)
    .map(r => ({runId: r.runId, observedOn: r.observedOn, results: r.results.filter(x => targets.some(t => sameModel(t, x)))}))
    .filter(r => r.results.length);
  return {schemaVersion: 1, task, runs};
}
/** @param {string} uid @param {string} prompt */
export const caseHash = (uid, prompt) => createHmac('sha256', uid).update(prompt.trim().normalize('NFC').replace(/\s+/gu, ' ')).digest('base64url').slice(0, 32);

/** @param {import('./store.mjs').UserRecord} user @param {string} task @param {string} difficulty @param {string} hash @param {number} nowMs */
export function assertNewCase(user, task, difficulty, hash, nowMs) {
  const fresh = user.labeled.filter(b => b.task === task && Date.parse(b.day) >= nowMs - RETAIN_DAYS * DAY);
  // The same question twice is one sample, not two.
  if (fresh.some(b => b.cases.some(c => c.h === hash))) throw new AppError('duplicate_case', 409);
  const day = new Date(nowMs).toISOString().slice(0, 10);
  const today = fresh.find(b => b.difficulty === difficulty && b.day === day);
  if (today ? today.cases.length >= MAX_CASES_PER_BATCH : fresh.length >= MAX_BATCHES_PER_TASK) throw new AppError('evidence_batch_full', 409);
}
/**
 * Labels one finished comparison against its reference, using the engine's own evaluator.
 * @param {import('./store.mjs').UserRecord} user
 * @param {{task: string, difficulty: string, hash: string, prompt: string, reference: any, targets: Target[], report: any, nowMs: number}} input
 */
export function label(user, {task, difficulty, hash, prompt, reference, targets, report, nowMs}) {
  assertNewCase(user, task, difficulty, hash, nowMs);
  const {models} = evaluate({cases: [{id: 'c1', prompt, reference}], targets, runs: [{caseId: 'c1', report: {results: report.results, provisionalTargetId: null}}]}, {});
  const outcomes = ['correct', 'incorrect', 'incomplete', 'error', 'notCalled', 'missing'];
  const results = models.map((/** @type {any} */ m) => ({provider: m.provider, model: m.model, outcome: /** @type {string} */ (outcomes.find(o => m[o] === 1))}));
  const day = new Date(nowMs).toISOString().slice(0, 10);
  user.labeled = user.labeled.filter(b => Date.parse(b.day) >= nowMs - RETAIN_DAYS * DAY);
  let batch = user.labeled.find(b => b.task === task && b.difficulty === difficulty && b.day === day);
  if (!batch) user.labeled.push(batch = {task, difficulty, day, cases: []});
  batch.cases.push({h: hash, results});
  return results;
}
/** @param {{results: import('./store.mjs').LabeledRow[]}[]} cases @param {Target[]} targets */
function profile(cases, targets) {
  return targets.map(t => {
    /** @type {Record<string, any>} */
    const row = {provider: t.provider, model: t.model, correct: 0, incorrect: 0, incomplete: 0, error: 0, notCalled: 0, missing: 0};
    for (const c of cases) row[c.results.find(r => sameModel(r, t))?.outcome ?? 'missing']++;
    return row;
  }).filter(r => r.missing < cases.length);
}
/** @param {import('./store.mjs').UserRecord} user @param {string} task @param {Target[]} targets */
export function evidenceTimeline(user, task, targets) {
  const batches = user.labeled.filter(b => b.task === task).flatMap(b => {
    const cases = b.cases.filter(c => c.results.some(r => targets.some(t => sameModel(t, r))));
    if (!cases.length) return [];
    return [{difficulty: b.difficulty, evaluatedOn: b.day, profile: {schemaVersion: 1, task, caseCount: cases.length, models: profile(cases, targets)}}];
  });
  return {schemaVersion: 1, task, batches};
}
/** What the evidence panel shows: observed counts with their 95% Wilson interval, or "insufficient".
 * @param {import('./store.mjs').UserRecord} user @param {number} nowMs */
export function evidenceSummary(user, nowMs) {
  /** @type {Map<string, any>} */
  const accuracy = new Map();
  const oldest = nowMs - 30 * DAY;
  for (const b of user.labeled) {
    if (Date.parse(b.day) < oldest) continue;
    for (const c of b.cases) for (const r of c.results) {
      const key = JSON.stringify([b.task, b.difficulty, r.provider, r.model]);
      let row = accuracy.get(key);
      if (!row) accuracy.set(key, row = {task: b.task, difficulty: b.difficulty, provider: r.provider, model: r.model, correct: 0, cases: 0, lastDay: b.day});
      row.cases++;
      if (r.outcome === 'correct') row.correct++;
      if (b.day > row.lastDay) row.lastDay = b.day;
    }
  }
  const performance = [];
  for (const task of TASKS) {
    /** @type {Target[]} */
    const models = [];
    for (const run of user.performance) if (run.task === task) for (const r of run.results) if (!models.some(m => sameModel(m, r))) models.push({id: 'm' + models.length, provider: r.provider, model: r.model});
    for (let i = 0; i < models.length; i += 6) {
      const targets = models.slice(i, i + 6);
      const w = performanceWindow({targets, task, evidence: performanceEvidence(user, task, targets), policy: performancePolicy(nowMs)}, {}, {now: () => nowMs});
      for (const t of w.targets) {
        const m = /** @type {Target} */ (targets.find(x => x.id === t.targetId));
        performance.push({task, provider: m.provider, model: m.model, recent: t.recent, baseline: t.baseline, completionDropDetected: t.completionDropDetected, latencyIncreaseDetected: t.latencyIncreaseDetected});
      }
    }
  }
  return {
    minSamples: MIN_SAMPLES,
    accuracy: [...accuracy.values()].map(r => ({...r, sufficient: r.cases >= MIN_SAMPLES, interval95: r.cases >= MIN_SAMPLES ? wilsonInterval95(r.correct, r.cases) : null})),
    performance,
  };
}
