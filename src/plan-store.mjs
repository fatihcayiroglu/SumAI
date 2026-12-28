// @ts-check
// A plan is an approval for exactly one dispatch of exactly one request by one user.
// Only a digest is kept, never the prompt. Expired, reused, foreign or altered plans fail.
import {createHash, randomBytes} from 'node:crypto';
import {AppError} from './errors.mjs';

/** Stable across property order. @param {unknown} value @returns {string} */
export function canonical(value) {
  if (value === undefined) return 'null';
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
  const o = /** @type {Record<string, unknown>} */ (value);
  return '{' + Object.keys(o).filter(k => o[k] !== undefined).sort().map(k => JSON.stringify(k) + ':' + canonical(o[k])).join(',') + '}';
}
/** @param {unknown} value */
export const digest = value => createHash('sha256').update(canonical(value)).digest('hex');

export function planStore({ttlMs = 120_000, perUser = 8, maxPlans = 5000, now = Date.now} = {}) {
  /** @type {Map<string, {uid: string, digest: string, expiresAt: number}>} */
  const plans = new Map();
  const drop = (/** @type {(p: {uid: string, expiresAt: number}) => boolean} */ match, count = Infinity) => {
    for (const [id, p] of plans) { if (count <= 0) break; if (match(p)) { plans.delete(id); count--; } }
  };
  return {
    /** @param {string} uid @param {string} hash */
    issue(uid, hash) {
      const t = now();
      drop(p => p.expiresAt <= t);
      let mine = 0;
      for (const p of plans.values()) if (p.uid === uid) mine++;
      if (mine >= perUser) drop(p => p.uid === uid, mine - perUser + 1);
      if (plans.size >= maxPlans) throw new AppError('server_busy', 503);
      const planId = randomBytes(24).toString('base64url');
      plans.set(planId, {uid, digest: hash, expiresAt: t + ttlMs});
      return {planId, expiresAt: t + ttlMs};
    },
    /** Consumes the plan whatever the outcome. @param {string} uid @param {unknown} planId @param {string} hash */
    redeem(uid, planId, hash) {
      const plan = typeof planId === 'string' ? plans.get(planId) : undefined;
      if (!plan || plan.uid !== uid) throw new AppError('plan_invalid', 409);
      plans.delete(/** @type {string} */ (planId));
      if (plan.expiresAt <= now()) throw new AppError('plan_expired', 409);
      if (plan.digest !== hash) throw new AppError('plan_changed', 409);
    },
    /** @param {string} uid */
    forget(uid) { drop(p => p.uid === uid); },
    size: () => plans.size,
  };
}
