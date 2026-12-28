// @ts-check
// Answers are cached per user. The previous process-wide cache could hand one user's
// answer to another; here the user id is part of the lookup and of every limit.
export function responseCache({ttlMs = 600_000, perUser = 20, maxChars = 20_000_000, now = Date.now} = {}) {
  /** @type {Map<string, {uid: string, body: string, expiresAt: number}>} */
  const entries = new Map();
  let chars = 0;
  const id = (/** @type {string} */ uid, /** @type {string} */ hash) => JSON.stringify([uid, hash]);
  const remove = (/** @type {string} */ key) => {
    const e = entries.get(key);
    if (e) { chars -= e.body.length; entries.delete(key); }
  };
  return {
    /** @param {string} uid @param {string} hash */
    get(uid, hash) {
      const key = id(uid, hash), e = entries.get(key);
      if (!e) return null;
      if (e.expiresAt <= now()) { remove(key); return null; }
      entries.delete(key);
      entries.set(key, e);
      return JSON.parse(e.body);
    },
    /** @param {string} uid @param {string} hash @param {unknown} value */
    set(uid, hash, value) {
      const key = id(uid, hash), body = JSON.stringify(value), t = now();
      if (body.length > maxChars / 10) return;
      remove(key);
      const mine = [];
      for (const [k, e] of entries) { if (e.expiresAt <= t) remove(k); else if (e.uid === uid) mine.push(k); }
      while (mine.length >= perUser) remove(/** @type {string} */ (mine.shift()));
      entries.set(key, {uid, body, expiresAt: t + ttlMs});
      chars += body.length;
      while (chars > maxChars) remove(/** @type {string} */ (entries.keys().next().value));
    },
    /** @param {string} uid */
    forget(uid) { for (const [k, e] of entries) if (e.uid === uid) remove(k); },
    stats: () => ({entries: entries.size, chars}),
  };
}
