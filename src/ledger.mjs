// @ts-check
// Spend accounting. The worst case is reserved before dispatch and settled afterwards.
// A call whose bill is unknown is charged at its reserved estimate, never at zero.
import {AppError} from './errors.mjs';
import {authorizeSpend, sumEstimates} from './engine.mjs';

const KEEP_DAYS = 31;
export const utcDay = (/** @type {number} */ ms) => new Date(ms).toISOString().slice(0, 10);

/** @param {import('./store.mjs').UserRecord} user @param {string} day */
function dayOf(user, day) {
  const d = user.ledger[day] ??= {spentUsd: 0, reserved: {}, calls: 0, unpricedCalls: 0, uncertainCalls: 0};
  const days = Object.keys(user.ledger).sort();
  for (const old of days.slice(0, Math.max(0, days.length - KEEP_DAYS))) delete user.ledger[old];
  return d;
}
/** Spent plus everything still reserved today. @param {import('./store.mjs').UserRecord} user @param {string} day */
export function committedUsd(user, day) {
  const d = user.ledger[day];
  return d ? sumEstimates([d.spentUsd, ...Object.values(d.reserved)]).value : 0;
}
/**
 * @param {import('./store.mjs').UserRecord} user @param {string} day @param {number | null} plannedUsd
 */
export function assertWithinDailyBudget(user, day, plannedUsd) {
  const limit = user.budget.dailyUsd;
  if (limit === null) return;
  if (plannedUsd === null) throw new AppError('missing_price_estimate', 400);
  const verdict = authorizeSpend(/** @type {any} */ ({estimateUsd: plannedUsd, spentTodayUsd: committedUsd(user, day), policy: {dailyLimitUsd: limit}}));
  if (!verdict.allowed) throw new AppError('daily_budget_exceeded', 402, {limitUsd: limit, committedUsd: committedUsd(user, day), plannedUsd});
}
/** Synchronous on purpose: check and reserve must not be separated by an await. */
export function reserve(/** @type {import('./store.mjs').UserRecord} */ user, /** @type {string} */ day, /** @type {string} */ id, /** @type {number | null} */ plannedUsd) {
  assertWithinDailyBudget(user, day, plannedUsd);
  dayOf(user, day).reserved[id] = plannedUsd ?? 0;
}
/**
 * @param {import('./store.mjs').UserRecord} user @param {string} day @param {string} id
 * @param {{observedUsd: number | null, reservedUsd: number | null}[]} cloudCalls one row per cloud target that was contacted
 */
export function settle(user, day, id, cloudCalls) {
  const d = dayOf(user, day), amounts = [d.spentUsd];
  delete d.reserved[id];
  for (const c of cloudCalls) {
    d.calls++;
    if (c.observedUsd !== null) amounts.push(c.observedUsd);
    else if (c.reservedUsd !== null) { amounts.push(c.reservedUsd); d.uncertainCalls++; }
    else d.unpricedCalls++;
  }
  d.spentUsd = sumEstimates(amounts).value;
}
