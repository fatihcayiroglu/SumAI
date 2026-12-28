// @ts-check
// Browser-side state. Everything saved is kept per signed-in user.
/** @typedef {{provider: string, model: string}} Model */
/** @typedef {{role: 'user' | 'assistant', content: string, meta?: any}} Turn */
/** @typedef {{title: string, time: string, history: Turn[]}} Session */

export const keyOf = (/** @type {Model} */ m) => m.provider + ':' + m.model;
export const sameModel = (/** @type {Model} */ a, /** @type {Model} */ b) => a.provider === b.provider && a.model === b.model;
/** @typedef {{models: (Model & {on: boolean})[] | null, strategy: string, policy: string, difficulty: string, task: string, localOnly: boolean, retry: boolean, confirmCost: boolean,
 *   maxTokens: number, timeoutSec: number, minAccuracyPercent: number, maxP95LatencyMs: number, maxTargets: number, consent: string[]}} Prefs */
/** @returns {Prefs} */
const defaults = () => ({
  models: null,
  strategy: 'parallel', policy: 'given-order', difficulty: 'auto', task: 'auto', localOnly: false, retry: false, confirmCost: false,
  maxTokens: 1024, timeoutSec: 60, minAccuracyPercent: 80, maxP95LatencyMs: 20000, maxTargets: 2, consent: [],
});
/** @typedef {{uid: string, name: string, photo: string | null, mode: string, me: any, evidence: any, prefs: Prefs, sessions: Session[], session: number, history: Turn[],
 *   document: {name: string, text: string} | null, image: {file: File, name: string, url: string} | null}} State `me` is the server's view: providers, models, budget. */
/** @type {State} */
export const state = {uid: '', name: '', photo: null, mode: 'genel', me: null, evidence: null, prefs: defaults(), sessions: [], session: -1, history: [], document: null, image: null};
/** @param {string} key */
function read(key) { try { return JSON.parse(localStorage.getItem(key) ?? 'null'); } catch { return null; } }
/** @param {string} key @param {unknown} value */
function write(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; } }

/** Keeps stored values only when they have the expected shape. @param {string} uid */
export function loadUser(uid) {
  state.uid = uid;
  const base = /** @type {Record<string, any>} */ (defaults()), saved = read('sumai_prefs_' + uid);
  if (saved && typeof saved === 'object') for (const k of Object.keys(base)) {
    if (k === 'models' ? Array.isArray(saved[k]) && saved[k].every((/** @type {any} */ m) => typeof m?.provider === 'string' && typeof m?.model === 'string')
      : k === 'consent' ? Array.isArray(saved[k]) && saved[k].every((/** @type {any} */ p) => typeof p === 'string')
        : typeof saved[k] === typeof base[k]) base[k] = saved[k];
  }
  state.prefs = /** @type {Prefs} */ (base);
  const sessions = read('sumai_sessions_' + uid);
  state.sessions = !Array.isArray(sessions) ? [] : sessions.filter(s => Array.isArray(s?.history)).map(s => ({
    title: String(s.title ?? ''), time: String(s.time ?? ''),
    history: s.history.filter((/** @type {any} */ m) => ['user', 'assistant'].includes(m?.role) && typeof m.content === 'string'),
  }));
  state.session = -1;
  state.history = [];
}
export const savePrefs = () => { write('sumai_prefs_' + state.uid, state.prefs); };
const cut = (/** @type {string} */ s) => s.length <= 8000 ? s : s.slice(0, 8000) + ' […]';
export function saveSessions() {
  // The browser's storage is small: when it is full, keep fewer of the oldest chats.
  for (let keep = 30; keep >= 1; keep = Math.floor(keep / 2)) {
    if (write('sumai_sessions_' + state.uid, state.sessions.slice(0, keep).map(s => ({...s, history: s.history.slice(-100).map(m => ({...m, content: cut(m.content)}))})))) return;
  }
}
export function forgetBrowserData() {
  for (const key of ['sumai_sessions_', 'sumai_prefs_']) try { localStorage.removeItem(key + state.uid); } catch { /* storage blocked */ }
}
/** @param {string} title */
export function recordSession(title) {
  if (state.session === -1) {
    state.sessions.unshift({title: title.slice(0, 35) + (title.length > 35 ? '…' : ''), time: new Date().toLocaleString([], {day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit'}), history: [...state.history]});
    state.sessions.length = Math.min(state.sessions.length, 30);
    state.session = 0;
  } else state.sessions[state.session].history = [...state.history];
  saveSessions();
}
/** @param {string} id */
export const provider = id => state.me?.providers.find((/** @type {any} */ p) => p.id === id) ?? {id, label: id, local: false, key: 'missing'};
/** @param {Model} m */
export const modelLabel = m => state.me?.models.find((/** @type {any} */ x) => sameModel(x, m))?.label ?? `${m.model} (${provider(m.provider).label})`;
/** The user's list; on first use the catalog defaults, with those lacking a key switched off. */
export function modelList() {
  if (!state.prefs.models) {
    const list = state.me.models.filter((/** @type {any} */ m) => m.default).map((/** @type {any} */ m) => ({provider: m.provider, model: m.model, on: provider(m.provider).key !== 'missing'}));
    if (!list.some((/** @type {any} */ m) => m.on)) for (const m of list) m.on = true;
    state.prefs.models = list;
  }
  return /** @type {(Model & {on: boolean})[]} */ (state.prefs.models);
}
export const selected = () => modelList().filter(m => m.on).map(({provider: p, model}) => ({provider: p, model}));
/** Measured accuracy of one model for one task and difficulty. @param {Model} m @param {string} task @param {string} difficulty */
export function reliability(m, task, difficulty) {
  const row = state.evidence?.accuracy.find((/** @type {any} */ a) => sameModel(a, m) && a.task === task && a.difficulty === difficulty);
  return {cases: row?.cases ?? 0, correct: row?.correct ?? 0, min: state.evidence?.minSamples ?? 10, interval: row?.interval95 ?? null};
}
