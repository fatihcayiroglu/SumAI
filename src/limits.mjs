// @ts-check
import {AppError} from './errors.mjs';

/** Fixed one-minute windows with a bounded number of tracked callers. */
export function rateLimiter({perMinute = 60, maxKeys = 20_000, now = Date.now} = {}) {
  /** @type {Map<string, {start: number, count: number}>} */
  const windows = new Map();
  return (/** @type {string} */ key) => {
    const t = now();
    let w = windows.get(key);
    if (!w || t - w.start >= 60_000) {
      windows.delete(key);
      if (windows.size >= maxKeys) windows.delete(/** @type {string} */ (windows.keys().next().value));
      w = {start: t, count: 0};
      windows.set(key, w);
    }
    if (++w.count > perMinute) throw new AppError('rate_limited', 429, {retryAfterSeconds: Math.max(1, Math.ceil((w.start + 60_000 - t) / 1000))});
  };
}
/** Caps running work per user and overall. */
export function concurrencyGate({perUser = 3, global = 32} = {}) {
  /** @type {Map<string, number>} */
  const active = new Map();
  let total = 0;
  return {
    /** @param {string} uid */
    enter(uid) {
      const mine = active.get(uid) ?? 0;
      if (mine >= perUser) throw new AppError('too_many_concurrent', 429, {retryAfterSeconds: 2});
      if (total >= global) throw new AppError('server_busy', 503, {retryAfterSeconds: 5});
      active.set(uid, mine + 1);
      total++;
      let left = false;
      return () => {
        if (left) return;
        left = true;
        total--;
        const n = (active.get(uid) ?? 1) - 1;
        if (n > 0) active.set(uid, n); else active.delete(uid);
      };
    },
    size: () => total,
  };
}
