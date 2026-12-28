// @ts-check
import {el, ask, toast} from './dom.js';
import {t} from './i18n.js';
import {api, explain} from './api.js';
import {state, savePrefs, provider, modelLabel, modelList, selected, sameModel, forgetBrowserData} from './state.js';
import {usd, number, seconds, interval} from './format.js';

/** @type {{consentFor: (providers: string[]) => Promise<any>, refresh: () => Promise<void>, changed: () => void, erased: () => void}} */
let hooks;
export const useSettingsHooks = (/** @type {typeof hooks} */ h) => { hooks = h; };
const problem = (/** @type {unknown} */ e) => toast(explain(e, p => provider(p).label));
/** @param {string} label @param {Node} control @param {string} [hint] */
const field = (label, control, hint) => el('label', {class: 'field'}, el('span', null, label), control, hint && el('span', {class: 'hint'}, hint));
/** @param {{value: string, label: string}[]} options @param {string} value @param {Record<string, any>} [props] */
export const choose = (options, value, props) => {
  const node = el('select', props ?? {}, ...options.map(o => el('option', {value: o.value}, o.label)));
  node.value = value;
  return node;
};
/** @param {string} key @param {number} min @param {number} max */
function prefNumber(key, min, max) {
  const prefs = /** @type {Record<string, any>} */ (state.prefs);
  const input = el('input', {type: 'number', min: String(min), max: String(max), step: '1', value: String(prefs[key]), onchange: () => {
    const v = Math.round(Number(input.value));
    prefs[key] = Number.isFinite(v) ? Math.min(max, Math.max(min, v)) : prefs[key];
    input.value = String(prefs[key]);
    savePrefs();
  }});
  return input;
}
/** @param {'retry' | 'confirmCost'} key @param {string} label */
const prefCheck = (key, label) => el('label', {class: 'check'}, el('input', {type: 'checkbox', checked: state.prefs[key], onchange: (/** @type {any} */ e) => { state.prefs[key] = e.target.checked; savePrefs(); }}), el('span', null, label));

/** @param {() => void} redraw */
function keysTab(redraw) {
  const {me} = state;
  const rows = me.providers.filter((/** @type {any} */ p) => !p.local).map((/** @type {any} */ p) => {
    const input = el('input', {type: 'password', placeholder: t('keyPlaceholder'), autocomplete: 'off', spellcheck: false, 'aria-label': `${p.label} ${t('keyPlaceholder')}`});
    const form = el('form', {class: 'row-form', onsubmit: async (/** @type {SubmitEvent} */ e) => {
      e.preventDefault();
      const key = input.value.trim();
      input.value = '';
      if (!key) return;
      try {
        await api('PUT', '/api/keys/' + p.id, {key});
        toast(t('saved'));
        await hooks.refresh();
        redraw();
      } catch (error) { problem(error); }
    }}, input, el('button', {class: 'btn', type: 'submit'}, t('save')), p.key === 'user' && el('button', {class: 'btn danger', type: 'button', onclick: async () => {
      try { await api('DELETE', '/api/keys/' + p.id); toast(t('deleted')); await hooks.refresh(); redraw(); } catch (error) { problem(error); }
    }}, t('delete')));
    const extra = p.id === 'custom' ? field(t('customHost'), choose([{value: '', label: t('customNone')}, ...me.customHosts.map((/** @type {string} */ h) => ({value: h, label: h}))], me.custom?.host ?? '', {onchange: async (/** @type {any} */ e) => {
      try { await api('PUT', '/api/settings', {custom: e.target.value ? {host: e.target.value} : null}); await hooks.refresh(); toast(t('saved')); } catch (error) { problem(error); }
    }}), t('customHint')) : null;
    return el('div', {class: 'key-row', dataset: {provider: p.id}}, el('div', {class: 'key-head'}, el('span', {class: 'provider-dot ' + p.id}), p.label, el('span', {class: 'tag ' + (p.key === 'missing' ? 'warn' : 'good')}, t({user: 'keyMine', operator: 'keyShared', missing: 'keyMissing'}[/** @type {'user'} */ (p.key)]))), form, extra);
  });
  return [el('div', {class: 'hint'}, t('keysIntro')), el('div', {class: 'notice' + (me.keysPersistent ? '' : ' warn')}, t(me.keysPersistent ? 'keysVault' : 'keysMemory')), el('div', null, ...rows), me.providers.some((/** @type {any} */ p) => p.local) && el('div', {class: 'hint'}, t('localNote'))];
}
/** @param {() => void} redraw */
function budgetTab(redraw) {
  const {me} = state, value = (/** @type {number | null} */ v) => v === null ? '' : String(v);
  const money = (/** @type {number | null} */ v, /** @type {string} */ max) => el('input', {type: 'number', min: '0', max, step: 'any', inputmode: 'decimal', value: value(v)});
  const one = money(me.budget.perRequestUsd, '1000'), day = money(me.budget.dailyUsd, '100000');
  const read = (/** @type {HTMLInputElement} */ i) => i.value.trim() === '' ? null : Number(i.value);
  const models = [...modelList(), ...me.models].filter((m, i, all) => !provider(m.provider).local && all.findIndex(x => sameModel(x, m)) === i);
  const pick = choose(models.map((m, i) => ({value: String(i), label: modelLabel(m)})), '0', {'aria-label': t('thModel')}), rateIn = money(null, '100000'), rateOut = money(null, '100000');
  const saveRate = async (/** @type {boolean} */ clear) => {
    const m = models[Number(pick.value)];
    try {
      await api('PUT', '/api/settings', {rate: {provider: m.provider, model: m.model, inputUsdPerMillion: clear ? null : read(rateIn), outputUsdPerMillion: clear ? null : read(rateOut)}});
      toast(t(clear ? 'deleted' : 'saved'));
      await hooks.refresh();
      redraw();
    } catch (e) { problem(e); }
  };
  return [
    el('form', {class: 'dlg-form', id: 'budgetForm', onsubmit: async (/** @type {SubmitEvent} */ e) => {
      e.preventDefault();
      try { await api('PUT', '/api/settings', {budget: {perRequestUsd: read(one), dailyUsd: read(day)}}); toast(t('saved')); await hooks.refresh(); redraw(); } catch (error) { problem(error); }
    }}, el('div', {class: 'grid2'}, field(t('budgetRequest'), one), field(t('budgetDaily'), day)), el('p', {class: 'hint'}, t('budgetHint')), el('button', {class: 'btn primary', type: 'submit'}, t('save'))),
    el('div', {class: 'notice'}, `${t('budgetSpent')}: ${usd(me.spentTodayUsd)} · ${t('budgetCalls')}: ${number(me.usageToday.calls)}`, me.usageToday.uncertainCalls > 0 && ` · ${t('budgetUncertain')}: ${me.usageToday.uncertainCalls}`, me.usageToday.unpricedCalls > 0 && ` · ${t('budgetUnpriced')}: ${me.usageToday.unpricedCalls}`),
    el('div', {class: 'grid2'}, field(t('maxTokens'), prefNumber('maxTokens', 16, 2048)), field(t('timeoutSec'), prefNumber('timeoutSec', 1, 120))),
    prefCheck('confirmCost', t('confirmCost')),
    el('h3', null, t('ratesTitle')), el('div', {class: 'hint'}, t('ratesHint')), field(t('thModel'), pick), el('div', {class: 'grid2'}, field(t('rateIn'), rateIn), field(t('rateOut'), rateOut)),
    el('div', {class: 'judge-row'}, el('button', {class: 'btn', type: 'button', onclick: () => saveRate(false)}, t('save')), el('button', {class: 'btn danger', type: 'button', onclick: () => saveRate(true)}, t('delete'))),
  ];
}
const routingTab = () => [
  prefCheck('retry', t('retry')),
  el('div', {class: 'grid2'}, field(t('minAccuracy'), prefNumber('minAccuracyPercent', 1, 100)), field(t('maxP95'), prefNumber('maxP95LatencyMs', 100, 120_000)), field(t('maxTargets'), prefNumber('maxTargets', 1, 6))),
  el('div', {class: 'hint'}, t('routingHint')), el('div', {class: 'notice'}, t('qualifiedHint')),
];
/** @param {string[]} heads @param {(string | Node)[][]} rows @param {string} empty */
const table = (heads, rows, empty) => rows.length ? el('div', {class: 'table-wrap'}, el('table', null, el('thead', null, el('tr', null, ...heads.map(h => el('th', null, t(h))))), el('tbody', null, ...rows.map(r => el('tr', null, ...r.map(c => el('td', null, c))))))) : el('div', {class: 'notice'}, t(empty));

/** @param {string} text @returns {{question: string, answer: string}[]} */
export function parseCases(text) {
  return text.split('\n').map((line, i) => ({line: line.trim(), n: i + 1})).filter(x => x.line).map(({line, n}) => {
    const at = line.lastIndexOf('|'), question = line.slice(0, at).trim(), answer = line.slice(at + 1).trim();
    if (at < 1 || !question || !answer) throw new Error(t('evalInvalid', {n}));
    return {question, answer};
  });
}
const rest = (/** @type {number} */ ms) => new Promise(resolve => { setTimeout(resolve, ms); });

/** @param {() => void} redraw */
function evidenceTab(redraw) {
  const e = state.evidence, min = e.minSamples;
  const accuracy = e.accuracy.map((/** @type {any} */ r) => { const i = r.interval95 && interval(r.interval95); return [modelLabel(r), t('task.' + r.task), t('difficulty.' + r.difficulty), `${r.correct}/${r.cases}`, i ? `${i.lo}–${i.hi}%` : t('insufficient', {n: r.cases, min})]; });
  const performance = e.performance.map((/** @type {any} */ r) => [modelLabel(r), t('task.' + r.task), r.recent.sufficient ? `${r.recent.complete}/${r.recent.attempted}` : t('insufficient', {n: r.recent.attempted, min}), r.recent.p95LatencyMs === null ? '—' : t('sec', {v: seconds(r.recent.p95LatencyMs)}),
    r.completionDropDetected ? el('span', {class: 'tag bad'}, t('trendDrop')) : r.latencyIncreaseDetected ? el('span', {class: 'tag warn'}, t('trendSlow')) : r.recent.sufficient && r.baseline.sufficient ? t('trendOk') : t('trendUnknown')]);
  const cases = el('textarea', {placeholder: t('evalPlaceholder'), id: 'evalCases'}), status = el('div', {class: 'hint', role: 'status'});
  const kind = choose([{value: 'number', label: t('evalNumber')}, {value: 'exact-text', label: t('evalText')}], 'number');
  const task = choose(['math', 'general', 'code', 'writing', 'analysis'].map(v => ({value: v, label: t('task.' + v)})), 'math');
  const difficulty = choose(['simple', 'standard', 'complex'].map(v => ({value: v, label: t('difficulty.' + v)})), 'standard');
  const run = el('button', {class: 'btn primary', type: 'button', id: 'evalRun', onclick: async () => {
    status.textContent = '';
    /** @type {ReturnType<typeof parseCases>} */
    let list;
    try { list = parseCases(cases.value); } catch (error) { status.textContent = /** @type {Error} */ (error).message; return; }
    const targets = selected();
    if (!list.length || !targets.length) { status.textContent = t(targets.length ? 'evalHint' : 'modelReq'); return; }
    if (list.length > 50) { status.textContent = t('evalMax'); return; }
    run.disabled = true;
    try {
      const cloud = [...new Set(targets.map(x => x.provider).filter(p => !provider(p).local))], consent = cloud.length ? await hooks.consentFor(cloud) : undefined;
      if (consent === null) { status.textContent = t('consentDenied'); return; }
      const body = (/** @type {{question: string, answer: string}} */ c) => ({question: c.question, targets, strategy: 'parallel', task: task.value, difficulty: difficulty.value, lang: document.documentElement.lang, maxTokens: state.prefs.maxTokens,
        timeoutMs: state.prefs.timeoutSec * 1000, recordEvaluation: true, localOnly: state.prefs.localOnly, check: kind.value === 'number' ? {kind: 'number', expected: Number(c.answer.replace(',', '.'))} : {kind: 'exact-text', expected: c.answer}, ...(consent ? {consent} : {})});
      // Price the first question before anything is sent; every later one is planned again anyway.
      const sample = await api('POST', '/api/plan', body(list[0])), total = sample.estimatedUsd === null ? null : sample.estimatedUsd * list.length;
      if (await ask({title: t('evalTitle'), body: [t('evalConfirm', {n: list.length, m: targets.length, cost: total === null ? t('unknown') : '≈ ' + usd(total)})], actions: [{label: t('cancel'), value: ''}, {label: t('yes'), value: 'yes', kind: 'primary'}]}) !== 'yes') return;
      let ok = 0, bad = 0;
      for (let i = 0; i < list.length; i++) {
        for (let tries = 0; ; tries++) {
          try {
            const plan = await api('POST', '/api/plan', body(list[i]));
            const out = await api('POST', '/api/chat', {...body(list[i]), planId: plan.planId});
            ok += out.labels?.length ?? 0;
            break;
          } catch (error) {
            const {code, details} = /** @type {any} */ (error);
            if (code === 'rate_limited' && tries < 3) { await rest(((details?.retryAfterSeconds ?? 5) + 1) * 1000); continue; }
            if (code !== 'duplicate_case') { status.textContent = explain(error, p => provider(p).label); throw error; }
            bad++;
            break;
          }
        }
        status.textContent = t('evalProgress', {i: i + 1, n: list.length});
      }
      toast(t('evalDone', {ok, bad}));
      await hooks.refresh();
      redraw();
    } catch (error) { if (!status.textContent || !/** @type {any} */ (error)?.code) status.textContent = explain(error); else status.textContent = explain(error, p => provider(p).label); await hooks.refresh(); } finally { run.disabled = false; }
  }}, t('evalRun'));
  return [el('div', {class: 'hint'}, t('evidenceIntro', {min})), el('h3', null, t('accuracyTable')), table(['thModel', 'thTask', 'thDiff', 'thCorrect', 'thInterval'], accuracy, 'noEvidence'),
    el('h3', null, t('performanceTable')), table(['thModel', 'thTask', 'thComplete', 'thP95', 'thTrend'], performance, 'noPerformance'),
    el('h3', null, t('evalTitle')), el('div', {class: 'hint'}, t('evalHint')), el('label', {class: 'field'}, el('span', {class: 'sr-only'}, t('evalTitle')), cases),
    el('div', {class: 'grid2'}, field(t('evalKind'), kind), field(t('task'), task), field(t('difficulty'), difficulty)), el('div', {class: 'judge-row'}, run, status)];
}
/** @param {() => void} redraw @param {() => void} close */
function privacyTab(redraw, close) {
  const list = state.prefs.consent;
  return [el('div', {class: 'hint'}, t('privacyIntro')),
    list.length ? el('div', null, ...list.map(p => el('div', {class: 'judge-row'}, provider(p).label, el('button', {class: 'link-btn danger', type: 'button', onclick: () => { state.prefs.consent = list.filter(x => x !== p); savePrefs(); redraw(); }}, t('revoke'))))) : el('div', {class: 'notice'}, t('privacyNone')),
    el('div', {class: 'notice'}, t('privacyStored')),
    el('div', null, el('button', {class: 'btn danger', type: 'button', id: 'eraseBtn', onclick: async () => {
      const answer = await ask({title: t('eraseAll'), body: [t('eraseConfirm')], actions: [{label: t('cancel'), value: ''}, {label: t('eraseServer'), value: 'server', kind: 'danger'}, {label: t('eraseBoth'), value: 'both', kind: 'danger'}]});
      if (!answer) return;
      try {
        await api('DELETE', '/api/data');
        if (answer === 'both') { forgetBrowserData(); hooks.erased(); }
        toast(t('deleted'));
        await hooks.refresh();
        close();
      } catch (e) { problem(e); }
    }}, t('eraseAll')))];
}
const TABS = {keys: 'tabKeys', budget: 'tabBudget', routing: 'tabRouting', evidence: 'tabEvidence', privacy: 'tabPrivacy'};
/** @param {string} [first] */
export async function openSettings(first = 'keys') {
  try { await hooks.refresh(); } catch (e) { problem(e); return; }
  let current = Object.hasOwn(TABS, first) ? first : 'keys';
  const body = el('div', {class: 'dlg-body', role: 'tabpanel'}), box = el('dialog', {id: 'settingsDialog', 'aria-label': t('settings')});
  const draw = () => {
    const make = /** @type {Record<string, () => any[]>} */ ({keys: () => keysTab(draw), budget: () => budgetTab(draw), routing: routingTab, evidence: () => evidenceTab(draw), privacy: () => privacyTab(draw, () => box.close())});
    body.replaceChildren(...make[current]().filter(Boolean));
    for (const b of tabs.children) b.setAttribute('aria-selected', String(/** @type {HTMLElement} */ (b).dataset.tab === current));
  };
  const tabs = el('div', {class: 'tabs', role: 'tablist'}, ...Object.entries(TABS).map(([id, label]) => el('button', {class: 'tab', role: 'tab', type: 'button', dataset: {tab: id}, onclick: () => { current = id; draw(); }}, t(label))));
  box.append(el('div', {class: 'dlg-head'}, el('h2', null, t('settings')), el('button', {class: 'icon-btn', type: 'button', 'aria-label': t('close'), onclick: () => box.close()}, '✕')), tabs, body);
  box.addEventListener('close', () => { box.remove(); hooks.changed(); });
  document.body.append(box);
  draw();
  box.showModal();
}
export async function openAddModel() {
  const {me} = state;
  const known = el('select'), id = el('input', {type: 'text', spellcheck: false, autocomplete: 'off', maxlength: 128}), info = el('div', {class: 'hint'});
  const pick = choose(me.providers.map((/** @type {any} */ p) => ({value: p.id, label: `${p.label}${p.key === 'missing' ? ' · ' + t('keyMissing') : ''}`})), me.providers[0].id);
  const show = () => {
    const m = me.models.find((/** @type {any} */ x) => x.provider === pick.value && x.model === id.value);
    info.textContent = provider(pick.value).local ? t('free') : m?.price ? t('priceOf', {in: m.price.input, out: m.price.output}) + ` · ${m.price.checkedOn}` : t('priceUnknown');
  };
  const fill = () => {
    const list = me.models.filter((/** @type {any} */ m) => m.provider === pick.value);
    known.replaceChildren(...list.map((/** @type {any} */ m) => el('option', {value: m.model}, m.label + (m.shutdownOn ? ` · ${t('retiring', {date: m.shutdownOn})}` : ''))));
    knownField.hidden = !list.length;
    id.value = list[0]?.model ?? '';
    show();
  };
  const knownField = field(t('knownModels'), known);
  pick.addEventListener('change', fill);
  known.addEventListener('change', () => { id.value = known.value; show(); });
  id.addEventListener('input', show);
  fill();
  if (await ask({title: t('addModelTitle'), body: [field(t('provider'), pick), knownField, field(t('modelId'), id, t('modelIdHint')), info], actions: [{label: t('cancel'), value: ''}, {label: t('add'), value: 'add', kind: 'primary'}]}) !== 'add') return;
  const model = id.value.trim(), list = modelList();
  if (!/^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$/.test(model) || model.includes('..')) { toast(t('err.invalid_model')); return; }
  const added = {provider: pick.value, model}, existing = list.find(m => sameModel(m, added)), room = list.filter(m => m.on).length < 6;
  if (existing) existing.on = existing.on || room;
  else list.push({...added, on: room});
  if (!room) toast(t('modelMax'));
  savePrefs();
  hooks.changed();
}
