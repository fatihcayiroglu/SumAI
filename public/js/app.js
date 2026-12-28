// @ts-check
import {$, el, ask, toast} from './dom.js';
import {t, useLang, currentLang, translate} from './i18n.js';
import {api, ApiError, explain} from './api.js';
import {startFirebase} from './auth.js';
import {state, loadUser, savePrefs, saveSessions, recordSession, provider, modelLabel, modelList, selected, sameModel, keyOf} from './state.js';
import {usd} from './format.js';
import {showWelcome, showUser, showTyping, showError, showAnswer, showNoAnswer, showStopped, showHistory, metaOf, useHooks} from './messages.js';
import {openSettings, openAddModel, useSettingsHooks, choose} from './settings.js';

const POLICIES = ['given-order', 'local-first', 'lowest-estimate', 'observed-performance', 'recent-performance', 'observed-accuracy', 'accuracy-cost', 'difficulty-adaptive', 'adaptive-cascade', 'qualified-cost'];
const EVIDENCE_POLICIES = new Set(['observed-accuracy', 'accuracy-cost', 'difficulty-adaptive', 'adaptive-cascade', 'qualified-cost']);
/** @type {AbortController | null} */
let running = null;
/** @type {{logout: () => Promise<void>} | null} */
let session = null;
const store = (/** @type {string} */ key, /** @type {string} */ value) => { try { localStorage.setItem(key, value); } catch { /* storage blocked */ } };

// ── Appearance ─────────────────────────────────────
function drawTheme() {
  const dark = document.documentElement.dataset.theme !== 'light';
  $('themeIcon').textContent = dark ? '☀️' : '🌙';
  $('themeLabel').textContent = t(dark ? 'themeLight' : 'themeDark');
}
function setLanguage(/** @type {string} */ next) {
  useLang(next);
  document.documentElement.lang = currentLang();
  $('langIcon').textContent = currentLang() === 'tr' ? '🇹🇷' : '🇬🇧';
  $('langLabel').textContent = currentLang().toUpperCase();
  translate(document);
  drawTheme();
  if (!state.me) return;
  drawSidebar();
  if (!running) { if (state.history.length) showHistory(state.history); else showWelcome(); }
}
const menu = (/** @type {boolean} */ open) => { $('app').classList.toggle('menu-open', open); $('menuBtn').setAttribute('aria-expanded', String(open)); };
function setStatus(/** @type {boolean} */ ok) {
  $('statusDot').classList.toggle('bad', !ok);
  $('statusText').textContent = t(ok ? 'online' : 'offline');
}
async function checkStatus() {
  try { setStatus((await fetch('/healthz', {cache: 'no-store', signal: AbortSignal.timeout(5000)})).ok); } catch { setStatus(false); }
}

// ── Sidebar ────────────────────────────────────────
function drawModels() {
  const list = modelList();
  $('modelList').replaceChildren(...list.map(m => {
    const p = provider(m.provider), info = state.me.models.find((/** @type {any} */ x) => sameModel(x, m));
    return el('div', {class: 'model-row', dataset: {model: keyOf(m)}},
      el('label', {class: 'model-checkbox', title: `${p.label} · ${m.model}`}, el('input', {type: 'checkbox', checked: m.on, onchange: (/** @type {any} */ e) => {
        const on = list.filter(x => x.on).length;
        if (e.target.checked && on >= 6) { e.target.checked = false; toast(t('modelMax')); return; }
        if (!e.target.checked && on <= 1) { e.target.checked = true; toast(t('modelReq')); return; }
        m.on = e.target.checked;
        savePrefs();
      }}), el('span', {class: 'provider-dot ' + m.provider}), el('span', {class: 'name'}, modelLabel(m))),
      p.key === 'missing' && el('button', {class: 'tag warn', type: 'button', onclick: () => openSettings('keys')}, t('keyMissing')), p.local && el('span', {class: 'tag'}, t('local')),
      info?.shutdownOn && el('span', {class: 'tag warn', title: t('retiring', {date: info.shutdownOn})}, '⏳'),
      list.length > 1 && el('button', {class: 'icon-btn', type: 'button', 'aria-label': `${t('remove')}: ${modelLabel(m)}`, onclick: () => {
        const at = list.indexOf(m);
        if (m.on && list.filter(x => x.on).length <= 1) { toast(t('modelReq')); return; }
        list.splice(at, 1);
        savePrefs();
        drawModels();
      }}, '✕'));
  }));
}
/** @param {string} id @param {{value: string, label: string}[]} options @param {'strategy' | 'policy' | 'difficulty' | 'task'} key */
function control(id, options, key) {
  const node = choose(options, state.prefs[key], {id, onchange: () => { state.prefs[key] = node.value; savePrefs(); drawRouting(); }});
  if (node.value !== state.prefs[key]) node.value = state.prefs[key] = options[0].value;
  $(id).replaceWith(node);
}
function drawRouting() {
  control('strategy', [{value: 'parallel', label: t('strategyParallel')}, {value: 'auto', label: t('strategyAuto')}, {value: 'sequential', label: t('strategySequential')}], 'strategy');
  control('policy', POLICIES.map(v => ({value: v, label: t('policy.' + v)})), 'policy');
  control('difficulty', ['auto', 'simple', 'standard', 'complex'].map(v => ({value: v, label: t('difficulty.' + v)})), 'difficulty');
  control('task', ['auto', 'general', 'code', 'math', 'writing', 'analysis'].map(v => ({value: v, label: t('task.' + v)})), 'task');
  const {strategy, policy} = state.prefs;
  $('policyField').hidden = strategy !== 'sequential';
  const measured = state.evidence?.accuracy.some((/** @type {any} */ a) => a.sufficient);
  $('strategyHint').replaceChildren(t({parallel: 'hintParallel', auto: 'hintAuto', sequential: 'hintSequential'}[/** @type {'auto'} */ (strategy)]),
    ...(!measured && (strategy === 'auto' || strategy === 'sequential' && EVIDENCE_POLICIES.has(policy)) ? [' ', el('button', {class: 'link-btn', type: 'button', onclick: () => openSettings('evidence')}, t('noEvidence'))] : []));
  $('localOnly').checked = state.prefs.localOnly;
}
function drawHistory() {
  $('histList').replaceChildren(...(state.sessions.length ? state.sessions.slice(0, 20).map((s, i) => el('div', {class: 'hist-item-wrap'},
    el('button', {class: 'hist-item' + (i === state.session ? ' active' : ''), type: 'button', onclick: () => {
      if (running) return;
      state.session = i;
      state.history = [...s.history];
      showHistory(state.history);
      drawHistory();
      menu(false);
    }}, el('div', {class: 'hist-title'}, s.title || t('untitled')), el('div', {class: 'hist-time'}, s.time)),
    el('button', {class: 'hist-del-btn', type: 'button', title: t('deleteChat'), 'aria-label': `${t('deleteChat')}: ${s.title}`, onclick: async () => {
      if (running || await ask({title: t('deleteChat'), body: [t('delConfirm')], actions: [{label: t('cancel'), value: ''}, {label: t('delete'), value: 'yes', kind: 'danger'}]}) !== 'yes') return;
      const at = state.sessions.indexOf(s);
      if (at < 0) return;
      state.sessions.splice(at, 1);
      saveSessions();
      if (at === state.session) newChat(); else if (at < state.session) state.session--;
      drawHistory();
    }}, '🗑️'))) : [el('div', {class: 'hist-empty'}, t('noHistory'))]));
}
function drawVotes() {
  const rows = Object.entries(state.me.votes).filter(([, v]) => v.up + v.down > 0);
  $('statsPanel').hidden = !rows.length;
  $('statsRows').replaceChildren(...rows.slice(0, 6).map(([key, v]) => {
    const [p, ...rest] = key.split(':'), fill = el('div', {class: 'stats-bar-fill'});
    fill.style.width = Math.round(v.up / (v.up + v.down) * 100) + '%';
    return el('div', {class: 'stats-row'}, el('div', {class: 'stats-model'}, el('span', {class: 'provider-dot ' + p}), el('span', null, modelLabel({provider: p, model: rest.join(':')}))), el('div', {class: 'stats-bar'}, fill), el('span', null, `👍${v.up} 👎${v.down}`));
  }));
}
function drawSpend() {
  const {spentTodayUsd, budget} = state.me;
  $('spendTag').textContent = budget.dailyUsd === null ? t('spendToday', {v: usd(spentTodayUsd)}) : t('spendLimit', {v: usd(spentTodayUsd), max: usd(budget.dailyUsd)});
}
function drawSidebar() { drawModels(); drawRouting(); drawHistory(); drawVotes(); drawSpend(); }
async function refresh() {
  const uid = state.uid, [me, evidence] = await Promise.all([api('GET', '/api/me'), api('GET', '/api/evidence')]);
  // The account may have changed while the request was on its way.
  if (state.uid !== uid) return;
  Object.assign(state, {me, evidence});
  drawVotes();
  drawSpend();
}

// ── Consent and planning ───────────────────────────
/** @param {string[]} providers @returns {Promise<{allowCloud: true, providers: string[]} | null>} */
async function consentFor(providers) {
  const missing = providers.filter(p => !state.prefs.consent.includes(p));
  if (missing.length) {
    const remember = el('input', {type: 'checkbox', id: 'consentRemember'});
    const answer = await ask({title: t('consentTitle'), body: [t('consentText'), el('ul', {class: 'consent-list'}, ...missing.map(p => el('li', null, provider(p).label))), el('label', {class: 'check'}, remember, el('span', null, t('consentRemember')))],
      actions: [{label: t('cancel'), value: ''}, {label: t('consentAllow'), value: 'allow', kind: 'primary'}]});
    if (answer !== 'allow') return null;
    if (remember.checked) { state.prefs.consent = [...new Set([...state.prefs.consent, ...missing])]; savePrefs(); }
  }
  return {allowCloud: true, providers};
}
/** @param {any} plan */
async function confirmPlan(plan) {
  const targets = plan.targets ?? [];
  return await ask({title: t('planTitle'), body: [
    el('div', {class: 'notice'}, `${t('planEstimate')}: ${usd(plan.cached ? 0 : plan.estimatedUsd)} · ${t('planCalls')}: ${plan.cached ? 0 : plan.cloudCalls}`),
    plan.cached && el('div', {class: 'hint'}, t('planCached')),
    ...(targets.length ? [el('div', null, `${t(plan.routing.policy ? 'planOrder' : 'modelsTitle')}:`), el('ol', {class: 'plan-list'}, ...targets.map((/** @type {any} */ x) => el('li', null, `${modelLabel(x)} — ${provider(x.provider).local ? t('free') : usd(x.estimatedUsd)}`)))] : []),
    plan.routing?.policy && el('div', {class: 'hint'}, t('whyPolicy', {policy: t('policy.' + plan.routing.policy)})),
    ...(plan.routing?.skippedPolicies ?? []).map((/** @type {any} */ s) => el('div', {class: 'hint'}, `${t('policy.' + s.policy)}: ${t('why.' + s.reason)}`)),
    el('div', {class: 'hint'}, t('planNone')),
  ].filter(Boolean), actions: [{label: t('cancel'), value: ''}, {label: t('planSend'), value: 'send', kind: 'primary'}]}) === 'send';
}
class Declined extends Error {}
/** Plan, optionally confirm, then run exactly that plan. One fresh plan if it went stale meanwhile.
 * @param {{plan: () => Promise<any>, run: (planId: string) => Promise<any>, preview: boolean}} steps */
async function approved({plan, run, preview}) {
  for (let tries = 0; ; tries++) {
    const p = await plan();
    if ((preview || state.prefs.confirmCost && !p.cached && p.cloudCalls > 0) && !await confirmPlan(p)) throw new Declined();
    try { return await run(p.planId); } catch (e) {
      if (tries || !(e instanceof ApiError) || !['plan_changed', 'plan_expired', 'plan_invalid'].includes(e.code)) throw e;
    }
  }
}

// ── Sending ────────────────────────────────────────
const shorten = (/** @type {string} */ s) => s.length <= 12_000 ? s : s.slice(0, 6000) + '\n[…]\n' + s.slice(-5000);
/** @param {string} question */
function chatRequest(question) {
  const {prefs} = state, last = [...state.history].reverse().find(m => m.role === 'assistant' && m.meta);
  return {
    question, lang: currentLang(), mode: state.mode, targets: selected(), strategy: prefs.strategy, ...(prefs.strategy === 'sequential' ? {policy: prefs.policy} : {}),
    difficulty: prefs.difficulty, ...(prefs.task === 'auto' ? {} : {task: prefs.task}), localOnly: prefs.localOnly, retry: prefs.retry, maxTokens: prefs.maxTokens, timeoutMs: prefs.timeoutSec * 1000,
    minAccuracyPercent: prefs.minAccuracyPercent, maxP95LatencyMs: prefs.maxP95LatencyMs, maxTargets: prefs.maxTargets,
    history: state.history.slice(-30).map(m => ({role: m.role, content: shorten(m.content)})), ...(state.document ? {document: state.document} : {}),
    ...(last ? {previous: {provider: last.meta.provider, model: last.meta.model}} : {}),
  };
}
/** @param {boolean} preview */
async function send(preview = false) {
  if (running || !state.me) return;
  const input = $('userInput'), image = state.image, uid = state.uid;
  const typed = input.value.trim();
  if (!typed && !state.document && !image) return;
  const question = typed || t(image ? 'analyzeImage' : 'analyzeDoc');
  const control = running = new AbortController();
  busy(true);
  let typing = /** @type {HTMLElement | null} */ (null), asked = false;
  const begin = () => {
    if (asked) return;
    asked = true;
    showUser(question, image?.url);
    typing = showTyping();
    input.value = '';
    resize();
  };
  try {
    const out = image ? await sendImage(question, image, control.signal, preview, begin) : await sendText(question, control.signal, preview, begin);
    if (state.uid !== uid) return;
    typing?.remove();
    /** @param {string} text @param {any} meta */
    const keep = (text, meta) => {
      const turn = {role: /** @type {const} */ ('assistant'), content: text, meta};
      state.history.push({role: 'user', content: question}, turn);
      recordSession(question);
      drawHistory();
      return turn;
    };
    if (out.answer) {
      const meta = metaOf(out);
      showAnswer(out.answer.text, meta, {out, question, turn: keep(out.answer.text, meta)});
      if (image) removeImage(); // its preview URL stays alive while the message shows it
    } else {
      const node = showNoAnswer(out, question, r => {
        const meta = metaOf({...out, answer: r});
        node.remove();
        showAnswer(r.text, meta, {out: {...out, answer: r, selection: 'first_complete_in_order'}, question, turn: keep(r.text, meta)});
      });
      if (!input.value) input.value = typed;
    }
    await refresh();
  } catch (e) {
    if (state.uid !== uid) return;
    typing?.remove();
    if (!input.value) { input.value = typed; resize(); }
    if (e instanceof Declined) toast(t(asked ? 'stopped' : 'consentDenied'));
    else if (e instanceof ApiError && e.code === 'cancelled') { showStopped(); refresh().catch(() => {}); } else showError(e);
  } finally {
    running = null;
    busy(false);
  }
}
/** @param {string} question @param {AbortSignal} signal @param {boolean} preview @param {() => void} begin */
async function sendText(question, signal, preview, begin) {
  const body = /** @type {any} */ (chatRequest(question)), cloud = [...new Set(body.targets.map((/** @type {any} */ x) => x.provider).filter((/** @type {string} */ p) => !provider(p).local))];
  if (cloud.length && !body.localOnly) {
    const consent = await consentFor(/** @type {string[]} */ (cloud));
    if (!consent) throw new Declined();
    body.consent = consent;
  }
  return approved({preview, plan: () => api('POST', '/api/plan', body, {signal}), run: planId => { begin(); return api('POST', '/api/chat', {...body, planId}, {signal}); }});
}
/** @param {string} question @param {{file: File}} image @param {AbortSignal} signal @param {boolean} preview @param {() => void} begin */
async function sendImage(question, {file}, signal, preview, begin) {
  if (state.prefs.localOnly) throw new ApiError('privacy_local_only_violation', 403);
  const vision = (/** @type {any} */ m) => state.me.models.some((/** @type {any} */ x) => x.vision && sameModel(x, m));
  const model = selected().find(vision) ?? state.me.models.find((/** @type {any} */ m) => m.vision);
  const consent = await consentFor(['gemini']);
  if (!consent) throw new Declined();
  const data = await file.arrayBuffer(), sha256 = [...new Uint8Array(await crypto.subtle.digest('SHA-256', data))].map(b => b.toString(16).padStart(2, '0')).join('');
  const request = {question, model: model.model, mode: state.mode, lang: currentLang(), localOnly: false, consent};
  return approved({preview, plan: () => api('POST', '/api/image/plan', {image: {sha256, mimeType: file.type, bytes: data.byteLength}, request}, {signal}), run: planId => {
    begin();
    const form = new FormData();
    form.append('request', JSON.stringify({...request, planId}));
    form.append('image', new Blob([data], {type: file.type}), 'image');
    return api('POST', '/api/image', form, {signal});
  }});
}
function busy(/** @type {boolean} */ on) { $('sendBtn').hidden = on; $('stopBtn').hidden = !on; $('previewBtn').disabled = on; }
function resize() { const x = $('userInput'); x.style.height = 'auto'; x.style.height = Math.min(x.scrollHeight, 130) + 'px'; }

// ── Attachments ────────────────────────────────────
function removeDocument() { state.document = null; $('docBanner').classList.remove('on'); }
function removeImage() { state.image = null; $('imgPreview').classList.remove('on'); $('imgThumb').removeAttribute('src'); }
async function pickDocument(/** @type {File} */ file) {
  const form = new FormData();
  form.append('file', file);
  $('docLabel').textContent = t('reading');
  $('docBanner').classList.add('on');
  try {
    if (file.size > 10 * 1024 * 1024) throw new ApiError('file_too_large', 413);
    const out = await api('POST', '/api/upload', form);
    // The engine uses at most 32,000 characters of it; keep one more part so the cut is reported.
    state.document = {name: out.filename, text: out.text.slice(0, 36_000)};
    $('docLabel').textContent = out.filename;
    if (out.truncated) toast(t('docTruncated'));
  } catch (e) { removeDocument(); toast(explain(e)); }
}
function pickImage(/** @type {File} */ file) {
  if (file.size > 10 * 1024 * 1024) { toast(t('err.file_too_large')); return; }
  if (!['image/jpeg', 'image/png', 'image/webp', 'image/gif'].includes(file.type)) { toast(t('err.unsupported_file')); return; }
  const reader = new FileReader();
  reader.onload = () => {
    state.image = {file, name: file.name, url: String(reader.result)};
    $('imgThumb').src = state.image.url;
    $('imgName').textContent = file.name;
    $('imgPreview').classList.add('on');
  };
  reader.readAsDataURL(file);
}

// ── Session ────────────────────────────────────────
function newChat() {
  if (running) return;
  state.history = [];
  state.session = -1;
  removeDocument();
  removeImage();
  showWelcome();
  drawHistory();
  menu(false);
}
/** @param {{uid: string, name: string, photo: string | null}} person */
async function login(person) {
  if (state.uid === person.uid && state.me) return;
  loadUser(person.uid);
  Object.assign(state, {name: person.name, photo: person.photo, me: null, evidence: null});
  $('loginOverlay').hidden = true;
  $('userBox').hidden = false;
  $('userName').textContent = person.name;
  $('userAvatar').replaceChildren(person.photo ? el('img', {class: 'user-avatar', src: person.photo, alt: '', referrerpolicy: 'no-referrer'}) : el('div', {class: 'user-avatar-placeholder', 'aria-hidden': 'true'}, person.name.charAt(0).toUpperCase()));
  showWelcome();
  try { await refresh(); } catch (e) { setStatus(false); showError(e); return; }
  if (state.uid !== person.uid) return;
  drawSidebar();
}
function logout() {
  running?.abort();
  // Nothing of this account may stay on screen for the next one.
  Object.assign(state, {uid: '', name: '', photo: null, me: null, evidence: null, sessions: [], session: -1, history: []});
  removeDocument();
  removeImage();
  $('userInput').value = '';
  for (const id of ['messages', 'histList', 'modelList', 'statsRows', 'userAvatar']) $(id).replaceChildren();
  for (const id of ['spendTag', 'userName']) $(id).textContent = '';
  $('statsPanel').hidden = $('userBox').hidden = true;
  for (const d of document.querySelectorAll('dialog')) d.close();
  $('loginOverlay').hidden = false;
}

function listen() {
  $('themeBtn').addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
    document.documentElement.dataset.theme = next;
    store('sumai_theme', next);
    drawTheme();
  });
  $('langBtn').addEventListener('click', () => { const next = currentLang() === 'tr' ? 'en' : 'tr'; store('sumai_lang', next); setLanguage(next); checkStatus(); });
  $('settingsBtn').addEventListener('click', () => { if (state.me) openSettings(); });
  $('menuBtn').addEventListener('click', () => menu(!$('app').classList.contains('menu-open')));
  $('backdrop').addEventListener('click', () => menu(false));
  $('statusBtn').addEventListener('click', checkStatus);
  $('logoutBtn').addEventListener('click', () => session?.logout().catch(() => toast(t('connErr'))));
  $('newChatBtn').addEventListener('click', newChat);
  $('addModelBtn').addEventListener('click', () => { if (state.me) openAddModel(); });
  $('localOnly').addEventListener('change', (/** @type {any} */ e) => { state.prefs.localOnly = e.target.checked; savePrefs(); });
  for (const b of document.querySelectorAll('[data-mode]')) b.addEventListener('click', () => {
    state.mode = /** @type {HTMLElement} */ (b).dataset.mode ?? 'genel';
    for (const x of document.querySelectorAll('[data-mode]')) { x.classList.toggle('active', x === b); x.setAttribute('aria-pressed', String(x === b)); }
  });
  document.querySelector('[data-mode="genel"]')?.classList.add('active');
  $('sendBtn').addEventListener('click', () => send());
  $('previewBtn').addEventListener('click', () => send(true));
  $('stopBtn').addEventListener('click', () => running?.abort());
  $('userInput').addEventListener('input', resize);
  $('userInput').addEventListener('keydown', (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } });
  for (const [button, input, pick] of /** @type {const} */ ([['fileBtn', 'fileIn', pickDocument], ['imgBtn', 'imgIn', pickImage]])) {
    $(button).addEventListener('click', () => $(input).click());
    $(input).addEventListener('change', () => { const file = $(input).files[0]; $(input).value = ''; if (file) pick(file); });
  }
  $('docRemove').addEventListener('click', removeDocument);
  $('imgRemove').addEventListener('click', removeImage);
}
async function start() {
  useHooks({quick: text => { $('userInput').value = text; $('userInput').focus(); resize(); }, consentFor, refresh, openSettings});
  useSettingsHooks({consentFor, refresh, changed: () => { if (state.me) drawSidebar(); }, erased: () => { loadUser(state.uid); newChat(); }});
  let lang = null;
  try { lang = localStorage.getItem('sumai_lang'); } catch { /* storage blocked */ }
  listen();
  setLanguage(lang ?? 'tr');
  $('statusText').textContent = t('connecting');
  try {
    const config = await api('GET', '/api/config');
    setStatus(true);
    if (config.authMode === 'local') { $('logoutBtn').hidden = true; await login({uid: 'local-user', name: t('localUser'), photo: null}); } else session = startFirebase({onLogin: login, onLogout: logout});
  } catch { setStatus(false); $('loginOverlay').hidden = false; $('googleError').textContent = t('connErr'); }
  setInterval(() => { if (!document.hidden) checkStatus(); }, 30_000);
}
start();
