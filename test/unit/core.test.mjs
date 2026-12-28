import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync, readdirSync, readFileSync, writeFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {UserStore} from '../../src/store.mjs';
import {planStore, digest} from '../../src/plan-store.mjs';
import {rateLimiter, concurrencyGate} from '../../src/limits.mjs';
import {reserve, settle, committedUsd} from '../../src/ledger.mjs';
import {googleKeySource} from '../../src/auth.mjs';
import {incidentLog} from '../../src/incidents.mjs';
import {strings} from '../../public/js/i18n.js';
import {loadConfig} from '../../src/config.mjs';
import {pricingFor, priceOf} from '../../src/catalog.mjs';

const folder = t => { const dir = mkdtempSync(join(tmpdir(), 'sumai-unit-')); t.after(() => rmSync(dir, {recursive: true, force: true})); return dir; };

test('store: concurrent saves keep every change and leave no temporary files', async t => {
  const dir = folder(t), store = new UserStore({dir});
  await Promise.all(Array.from({length: 50}, async (_, i) => { store.get('a').votes['m' + i] = {up: 1, down: 0}; await store.save('a'); }));
  assert.equal(Object.keys(new UserStore({dir}).get('a').votes).length, 50);
  assert.equal(readdirSync(join(dir, 'users')).length, 1);
});
test('store: a damaged file stops with an error and is not overwritten', async t => {
  const dir = folder(t), store = new UserStore({dir});
  store.get('a').totalChats = 3;
  await store.save('a');
  const file = join(dir, 'users', readdirSync(join(dir, 'users'))[0]);
  writeFileSync(file, '{"yarım');
  assert.throws(() => new UserStore({dir}).get('a'), {code: 'user_record_unreadable'});
  assert.equal(readFileSync(file, 'utf8'), '{"yarım');
});
test('store: memory stays bounded and evicted users reload', async t => {
  const store = new UserStore({dir: folder(t), maxCached: 10});
  for (let i = 0; i < 100; i++) { store.get('u' + i).totalChats = i; await store.save('u' + i); }
  let held = 0;
  for (let i = 0; i < 100; i++) if (store.entry('u' + i)) held++;
  assert.equal(held, 10);
  assert.equal(store.get('u5').totalChats, 5);
});
test('plans: digest ignores key order, and one user cannot fill the store', () => {
  assert.equal(digest({a: 1, b: [2, {c: 3, d: undefined}]}), digest({b: [2, {c: 3}], a: 1}));
  assert.notEqual(digest({a: '1'}), digest({a: 1}));
  const plans = planStore({perUser: 3});
  for (let i = 0; i < 100; i++) plans.issue('a', 'h');
  assert.equal(plans.size(), 3);
});
test('limits: windows reset and slots come back once', () => {
  let clock = 0;
  const hit = rateLimiter({perMinute: 2, now: () => clock});
  hit('a'); hit('a');
  assert.throws(() => hit('a'), {code: 'rate_limited'});
  clock = 61_000;
  hit('a');
  const gate = concurrencyGate({perUser: 1, global: 2}), leave = gate.enter('a');
  assert.throws(() => gate.enter('a'), {code: 'too_many_concurrent'});
  gate.enter('b');
  assert.throws(() => gate.enter('c'), {code: 'server_busy'});
  leave(); leave();
  gate.enter('c');
  assert.throws(() => gate.enter('d'), {code: 'server_busy'}, 'releasing twice must not free two slots');
});
test('ledger: an unknown bill counts at its estimate', t => {
  const store = new UserStore({dir: folder(t)}), user = store.get('a');
  user.budget.dailyUsd = 1;
  reserve(user, '2026-12-28', 'x', .6);
  assert.throws(() => reserve(user, '2026-12-28', 'y', .5), {code: 'daily_budget_exceeded'});
  settle(user, '2026-12-28', 'x', [{observedUsd: null, reservedUsd: .6}]);
  assert.equal(committedUsd(user, '2026-12-28'), .6);
  reserve(user, '2026-12-29', 'z', .9);
});
test('Google keys: cached, refreshed for a rotation, and not fetched per unknown kid', async () => {
  let fetches = 0, clock = 0;
  const {publicKey} = (await import('node:crypto')).generateKeyPairSync('rsa', {modulusLength: 2048});
  const source = googleKeySource({now: () => clock, fetcher: async () => { fetches++; return new Response(JSON.stringify({keys: [{...publicKey.export({format: 'jwk'}), kid: 'k1'}]}), {headers: {'cache-control': 'max-age=3600'}}); }});
  assert.ok(await source('k1'));
  for (let i = 0; i < 20; i++) assert.equal(await source('yok' + i), null);
  assert.equal(fetches, 1);
  clock = 3601_000;
  await source('k1');
  assert.equal(fetches, 2);
});
test('incidents: a rejected key blocks until replaced, a rate limit until its time', () => {
  let clock = 0;
  const log = incidentLog({now: () => clock}), on = p => log.holds('a', [{provider: p}]).length;
  log.record('a', [{provider: 'openai', status: 'error', error: 'http_401', errorCategory: 'authentication_or_permission'}, {provider: 'gemini', status: 'error', error: 'http_429', errorCategory: 'rate_limit_or_quota', retryAfterSeconds: 120}]);
  clock = 100_000;
  assert.deepEqual([on('openai'), on('gemini')], [1, 1]);
  clock = 121_000;
  assert.deepEqual([on('openai'), on('gemini')], [1, 0]);
  log.clear('a', 'openai');
  assert.equal(on('openai'), 0);
});
test('prices: dated entries switch on their day, old ones expire instead of misleading', () => {
  const config = loadConfig({}), pricing = pricingFor(config, {rates: {}}), at = (m, day) => priceOf(pricing, 'gemini', m, Date.parse(day))?.rates.inputUsdPerMillion ?? null;
  assert.equal(at('gemini-3.8-flash', '2027-01-02'), 2 * at('gemini-3.8-flash', '2026-12-30'));
  assert.equal(at('gemini-3.5-flash-lite', '2028-01-01'), null);
  for (const m of config.models) if (m.provider !== 'ollama') assert.ok(priceOf(pricing, m.provider, m.model, Date.parse('2026-12-28T12:00:00Z')), m.model);
});
test('Turkish and English have the same texts with the same placeholders, and every used key exists', () => {
  const holes = s => [...s.matchAll(/\{(\w+)\}/g)].map(m => m[1]).sort().join();
  assert.deepEqual(Object.keys(strings.tr).sort(), Object.keys(strings.en).sort());
  for (const [key, text] of Object.entries(strings.tr)) assert.equal(holes(text), holes(strings.en[key]), key);
  const root = new URL('../../public/', import.meta.url), html = readFileSync(new URL('index.html', root), 'utf8');
  const code = readdirSync(new URL('js/', root)).filter(f => f !== 'i18n.js').map(f => readFileSync(new URL('js/' + f, root), 'utf8')).join('\n');
  const used = [...html.matchAll(/data-i18n(?:-label)?="(\w+)"/g), ...code.matchAll(/\bt\('([\w.-]+)'[,)]/g)].map(m => m[1]);
  assert.ok(used.length > 150);
  for (const key of used) assert.ok(Object.hasOwn(strings.tr, key), 'missing text: ' + key);
});
