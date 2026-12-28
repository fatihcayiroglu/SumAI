// @ts-check
// One file per user, written atomically. The file name is a hash of the user id.
// The previous version's userdata.json is only ever read, never changed: rolling back
// to the old release finds its data exactly as it left it.
import {mkdirSync, readFileSync, rmSync} from 'node:fs';
import {open, rename, rm} from 'node:fs/promises';
import {createHash, randomBytes} from 'node:crypto';
import {join} from 'node:path';

const VERSION = 2;
/**
 * @typedef {{provider: string, model: string, outcome: string, latencyMs: number | null}} PerformanceRow
 * @typedef {{task: string, runId: string, observedOn: string, results: PerformanceRow[]}} PerformanceRun
 * @typedef {{provider: string, model: string, outcome: string}} LabeledRow
 * @typedef {{task: string, difficulty: string, day: string, cases: {h: string, results: LabeledRow[]}[]}} LabeledBatch
 * @typedef {{spentUsd: number, reserved: Record<string, number>, calls: number, unpricedCalls: number, uncertainCalls: number}} LedgerDay
 * @typedef {{iv: string, tag: string, data: string, savedAt: number}} SealedKey
 * @typedef {{inputUsdPerMillion: number, outputUsdPerMillion: number, setOn: string}} UserRate
 * @typedef {{perRequestUsd: number | null, dailyUsd: number | null}} BudgetSettings
 * @typedef {{
 *   schemaVersion: number,
 *   legacy: {votes: Record<string, number>, totalChats: number, lastSeen: string | null} | null,
 *   totalChats: number,
 *   votes: Record<string, {up: number, down: number}>,
 *   budget: BudgetSettings,
 *   custom: {host: string} | null,
 *   rates: Record<string, UserRate>,
 *   performance: PerformanceRun[],
 *   labeled: LabeledBatch[],
 *   ledger: Record<string, LedgerDay>,
 *   keys: Record<string, SealedKey>
 * }} UserRecord
 */
/** @returns {UserRecord} */
const blank = () => ({schemaVersion: VERSION, legacy: null, totalChats: 0, votes: {}, budget: {perRequestUsd: null, dailyUsd: null},
  custom: null, rates: {}, performance: [], labeled: [], ledger: {}, keys: {}});

/** @param {unknown} e */
const missing = e => /** @type {NodeJS.ErrnoException} */ (e)?.code === 'ENOENT';

export class UserStore {
  /** @type {Map<string, {record: UserRecord, dirty: boolean, writing: Promise<void> | null}>} */
  #users = new Map();
  /** @type {Record<string, any> | null} */
  #legacy = null;
  /** @param {{dir: string, legacyFile?: string, maxCached?: number}} options */
  constructor({dir, legacyFile, maxCached = 500}) {
    this.dir = join(dir, 'users');
    this.maxCached = maxCached;
    mkdirSync(this.dir, {recursive: true, mode: 0o700});
    if (legacyFile) {
      try {
        const raw = JSON.parse(readFileSync(legacyFile, 'utf8'));
        if (raw && typeof raw === 'object' && !Array.isArray(raw)) this.#legacy = raw;
      } catch (e) { if (!missing(e)) console.warn(JSON.stringify({event: 'legacy_userdata_unreadable'})); }
    }
  }
  /** @param {string} uid */
  #path(uid) { return join(this.dir, createHash('sha256').update(uid).digest('hex') + '.json'); }
  /** @param {string} uid @returns {UserRecord} */
  #load(uid) {
    try {
      const raw = JSON.parse(readFileSync(this.#path(uid), 'utf8'));
      if (raw?.schemaVersion !== VERSION) throw Object.assign(new Error('unsupported_user_record'), {code: 'unsupported_user_record'});
      return {...blank(), ...raw};
    } catch (e) {
      // A damaged record must stop here. Starting blank would later overwrite the user's data.
      if (!missing(e)) throw Object.assign(new Error('user_record_unreadable'), {code: 'user_record_unreadable'});
    }
    const record = blank(), old = this.#legacy && Object.hasOwn(this.#legacy, uid) ? this.#legacy[uid] : null;
    if (old && typeof old === 'object') {
      const n = (/** @type {unknown} */ v) => Number.isSafeInteger(v) && /** @type {number} */ (v) >= 0 ? /** @type {number} */ (v) : 0;
      record.legacy = {
        votes: Object.fromEntries(['gemini', 'gpt', 'ollama'].map(k => [k, n(old.votes?.[k])])),
        totalChats: n(old.totalChats), lastSeen: typeof old.lastSeen === 'string' ? old.lastSeen.slice(0, 40) : null,
      };
      record.totalChats = record.legacy.totalChats;
    }
    return record;
  }
  /** Do not keep the result across an await; call get() again. @param {string} uid */
  get(uid) {
    let entry = this.#users.get(uid);
    if (entry) this.#users.delete(uid);
    else {
      entry = {record: this.#load(uid), dirty: false, writing: null};
      if (this.#users.size >= this.maxCached) {
        for (const [key, e] of this.#users) if (!e.dirty && !e.writing) { this.#users.delete(key); break; }
      }
    }
    this.#users.set(uid, entry);
    return entry.record;
  }
  /** Resolves once the current state is on disk. Concurrent saves share one write. @param {string} uid */
  async save(uid) {
    this.get(uid);
    const entry = /** @type {NonNullable<ReturnType<typeof this.entry>>} */ (this.entry(uid));
    entry.dirty = true;
    while (entry.dirty || entry.writing) {
      if (entry.writing) { await entry.writing.catch(() => {}); continue; }
      entry.dirty = false;
      entry.writing = this.#write(this.#path(uid), JSON.stringify(entry.record)).finally(() => { entry.writing = null; });
      try { await entry.writing; } catch (e) { entry.dirty = true; throw e; }
    }
  }
  /** @param {string} uid */
  entry(uid) { return this.#users.get(uid); }
  /** @param {string} path @param {string} body */
  async #write(path, body) {
    const temp = `${path}.${randomBytes(6).toString('hex')}.tmp`;
    try {
      const file = await open(temp, 'wx', 0o600);
      try { await file.writeFile(body); await file.sync(); } finally { await file.close(); }
      await rename(temp, path);
    } catch (e) { await rm(temp, {force: true}); throw e; }
  }
  /** Removes everything this version stored about a user. @param {string} uid */
  async erase(uid) {
    const entry = this.#users.get(uid);
    if (entry?.writing) await entry.writing.catch(() => {});
    this.#users.delete(uid);
    rmSync(this.#path(uid), {force: true});
    const record = this.get(uid);
    // Keep the old release's counters from reappearing after a deletion request.
    record.legacy = null;
    record.totalChats = 0;
    if (this.#legacy && Object.hasOwn(this.#legacy, uid)) await this.save(uid);
  }
  async close() {
    for (const [uid, e] of this.#users) if (e.dirty || e.writing) await this.save(uid);
  }
}
