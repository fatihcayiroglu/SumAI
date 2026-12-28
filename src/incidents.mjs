// @ts-check
// Remembers a provider's recent failure per user so the next request does not walk into the
// same limit again. RC103 recovery holds do the enforcing; this only keeps the facts.
const HARD = new Set(['authentication_or_permission', 'security_rejection']);
const SOFT_HOLD_MS = {rate_limit_or_quota: 60_000, provider_server_error: 15_000, timeout: 0, transport_or_response_error: 0};
const MAX_USERS = 5000, FORGET_MS = 3600_000;

export function incidentLog({now = Date.now} = {}) {
  /** @type {Map<string, Map<string, {category: string, untilMs: number | null, at: number}>>} */
  const users = new Map();
  return {
    /** @param {string} uid @param {any[]} results */
    record(uid, results) {
      let mine = users.get(uid);
      for (const r of results) {
        if (r.status === 'ok') { mine?.delete(r.provider); continue; }
        if (r.status !== 'error' || r.error === 'cancelled') continue;
        const hard = HARD.has(r.errorCategory);
        const base = SOFT_HOLD_MS[/** @type {keyof typeof SOFT_HOLD_MS} */ (r.errorCategory)] ?? 0;
        const hold = hard ? 0 : Math.max(base, Math.min(r.retryAfterSeconds ?? 0, 86_400) * 1000);
        if (!hard && !hold) continue;
        if (!mine) {
          if (users.size >= MAX_USERS) users.delete(/** @type {string} */ (users.keys().next().value));
          users.set(uid, mine = new Map());
        }
        mine.set(r.provider, {category: r.errorCategory, untilMs: hard ? null : now() + hold, at: now()});
      }
      if (mine && !mine.size) users.delete(uid);
    },
    /** Holds in the engine's `recovery` shape. @param {string} uid @param {{provider: string}[]} targets */
    holds(uid, targets) {
      const mine = users.get(uid);
      if (!mine) return [];
      const out = [];
      for (const [provider, i] of mine) {
        // An expired hold is simply over; a rejected key stays blocked until it is replaced or an hour passes.
        if (i.untilMs !== null ? i.untilMs <= now() : now() - i.at > FORGET_MS) { mine.delete(provider); continue; }
        if (targets.some(t => t.provider === provider)) out.push({provider, category: i.category, untilMs: i.untilMs, allowProbe: false});
      }
      return out;
    },
    /** @param {string} uid @param {string} [provider] */
    clear(uid, provider) { if (provider) users.get(uid)?.delete(provider); else users.delete(uid); },
  };
}
