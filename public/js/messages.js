// @ts-check
import {el, $} from './dom.js';
import {t} from './i18n.js';
import {api, explain} from './api.js';
import {renderMarkdown} from './markdown.js';
import {state, modelLabel, provider, selected, sameModel, keyOf, reliability, recordSession} from './state.js';
import {usd, number, seconds, interval, failure, skipReason, reviewProblem} from './format.js';

const MAX_SHOWN = 120;
/** @type {{quick: (text: string) => void, consentFor: (providers: string[]) => Promise<any>, refresh: () => Promise<void>, openSettings: (tab: string) => void}} */
let hooks;
export const useHooks = (/** @type {typeof hooks} */ h) => { hooks = h; };
/** @param {'user' | 'ai'} role */
function avatar(role) {
  if (role === 'ai') return el('div', {class: 'avatar ai', 'aria-hidden': 'true'}, '✦');
  return el('div', {class: 'avatar user', 'aria-hidden': 'true'}, state.photo ? el('img', {src: state.photo, alt: '', referrerpolicy: 'no-referrer'}) : (state.name || '?').charAt(0).toUpperCase());
}
function wrap() {
  const box = $('messages');
  let inner = box.querySelector('.msg-wrap');
  if (!inner || $('welcome')) { inner = el('div', {class: 'msg-wrap'}); box.replaceChildren(inner); }
  return inner;
}
/** @param {'user' | 'ai'} role @param {...(Node | string)} parts */
function add(role, ...parts) {
  const inner = wrap(), node = el('div', {class: 'message ' + role}, avatar(role), el('div', {class: 'msg-body'}, ...parts));
  inner.append(node);
  // Long chats: drop the oldest nodes so the page does not grow without limit.
  const shown = inner.querySelectorAll('.message');
  if (shown.length > MAX_SHOWN) {
    for (let i = 0; i < shown.length - MAX_SHOWN; i++) shown[i].remove();
    if (!inner.querySelector('.older')) inner.prepend(el('div', {class: 'hint older'}, t('olderHidden')));
  }
  $('messages').scrollTop = $('messages').scrollHeight;
  return node;
}
export function showWelcome() {
  const first = state.name.split(' ')[0];
  $('messages').replaceChildren(el('div', {class: 'msg-wrap'}, el('div', {class: 'welcome', id: 'welcome'},
    el('div', {class: 'welcome-icon', 'aria-hidden': 'true'}, '✦'), el('h1', null, `${t('hello')} ${first}! ${t('iam')}`), el('p', null, t('welcomeSub')),
    el('div', {class: 'quick-grid'}, ...['✍️', '📄', '💻', '🧠'].map((icon, i) => el('button', {class: 'quick-card', type: 'button', onclick: () => hooks.quick(t(`q${i + 1}Q`))},
      el('div', {class: 'qc-icon', 'aria-hidden': 'true'}, icon), el('div', {class: 'qc-title'}, t(`q${i + 1}T`)), el('div', {class: 'qc-sub'}, t(`q${i + 1}S`))))))));
}
/** @param {string} text @param {string} [imageUrl] */
export function showUser(text, imageUrl) {
  const bubble = el('div', {class: 'bubble'}, renderMarkdown(text));
  if (imageUrl) bubble.prepend(el('img', {class: 'msg-img', src: imageUrl, alt: ''}));
  return add('user', bubble);
}
export const showTyping = () => add('ai', el('div', {class: 'bubble'}, el('div', {class: 'typing', role: 'status', 'aria-label': t('connecting')}, el('span'), el('span'), el('span'))));

/** @param {unknown} error */
export function showError(error) {
  const code = /** @type {any} */ (error)?.code;
  const go = ['missing_api_key', 'custom_host_not_allowed'].includes(code) || /^missing_or_invalid_key_/.test(code ?? '') ? ['openKeys', 'keys']
    : ['estimated_budget_exceeded', 'daily_budget_exceeded', 'missing_price_estimate', 'image_cost_unknown'].includes(code) ? ['openBudget', 'budget']
      : ['fresh_evidence_required', 'no_qualified_provider', 'insufficient_accuracy'].includes(code) ? ['openEvidence', 'evidence'] : code === 'retry_unsupported_for_policy' ? ['tabRouting', 'routing'] : null;
  return add('ai', el('div', {class: 'bubble', role: 'alert'}, el('p', null, '⚠️ ' + explain(error, p => provider(p).label))),
    el('div', {class: 'msg-meta'}, el('span', {class: 'model-badge error'}, t('errPrefix')), go && el('button', {class: 'link-btn', type: 'button', onclick: () => hooks.openSettings(go[1])}, t(go[0]))));
}
/** @param {any} meta */
function votes(meta) {
  const send = async (/** @type {number} */ vote) => {
    if (meta.vote === vote) return;
    try {
      const out = await api('POST', '/api/vote', {provider: meta.provider, model: meta.model, vote, previous: meta.vote ?? null});
      meta.vote = vote;
      state.me.votes = out.votes;
      mark();
      if (state.session !== -1) recordSession('');
      await hooks.refresh();
    } catch (e) { console.error(/** @type {any} */ (e)?.code); }
  };
  const button = (/** @type {number} */ v, /** @type {string} */ icon, /** @type {string} */ label) => el('button', {class: 'vote-btn', type: 'button', title: t(label), 'aria-label': t(label), onclick: () => send(v)}, icon);
  const up = button(1, '👍', 'voteUp'), down = button(-1, '👎', 'voteDown');
  const mark = () => { for (const [b, v] of /** @type {const} */ ([[up, 1], [down, -1]])) { b.classList.toggle('voted', meta.vote === v); b.setAttribute('aria-pressed', String(meta.vote === v)); } };
  mark();
  return el('div', {class: 'vote-btns'}, up, down);
}
/** @param {any} m */
function metrics(m) {
  const box = el('div', {class: 'metrics'});
  if (m.latencyMs !== null && m.latencyMs !== undefined) box.append(el('span', null, t('mLatency', {v: seconds(m.latencyMs)})));
  box.append(el('span', null, m.inputTokens === null || m.outputTokens === null || m.inputTokens === undefined ? t('mTokensUnknown')
    : t('mTokens', {in: number(m.inputTokens), out: number(m.outputTokens)}) + (m.reasoningTokens ? ' ' + t('mReasoning', {v: number(m.reasoningTokens)}) : '')));
  box.append(el('span', {title: t('observedNote')}, m.local ? '💲 ' + t('free') : t('mCost', {obs: usd(m.observedUsd), est: usd(m.estimatedUsd)})));
  return box;
}
/** @param {any} m */
function trust(m) {
  const r = reliability(m, m.task, m.difficulty), names = {task: t('task.' + m.task), diff: t('difficulty.' + m.difficulty)};
  const i = r.interval && interval(r.interval);
  return el('div', {class: 'reliability ' + (i ? 'good' : 'none'), dataset: {reliability: i ? 'measured' : 'insufficient'}},
    i ? '✔ ' + t('relGood', {c: r.correct, n: r.cases, ...i, ...names}) : 'ⓘ ' + t('relNone', {n: r.cases, min: r.min}), m.completion === 'truncated' && ' ' + t('relNoneTruncated'));
}
/** @param {any} out */
function why(out) {
  const {routing, context} = out, winner = modelLabel(out.answer), body = el('div', {class: 'fold-body'});
  const line = (/** @type {string} */ text) => body.append(el('div', null, text));
  if (!routing) { line(t('whyModeImage')); return el('details', {class: 'fold'}, el('summary', null, t('why')), body); }
  line(t({fastest_complete: 'whyFastest', only_model: 'whyOnly', first_complete_in_order: 'whyOrder'}[/** @type {'only_model'} */ (out.selection)] ?? 'whyOrder', {model: winner}));
  if (routing.policy) line(t('whyPolicy', {policy: t('policy.' + routing.policy)}));
  line(t('whyDifficulty', {task: t('task.' + routing.task), diff: t('difficulty.' + routing.difficulty), src: t(routing.difficultySource === 'caller_selected' ? 'srcUser' : 'srcAuto')}));
  if (routing.session?.kept) line(t('whySession'));
  if (routing.retryDisabled) line(t('whyRetryOff'));
  if (routing.skippedPolicies.length) body.append(el('div', null, t('whySkipped') + ':'), el('ul', {class: 'hint'}, ...routing.skippedPolicies.map((/** @type {any} */ s) => el('li', null, `${t('policy.' + s.policy)} — ${t('why.' + s.reason)}`))));
  if (routing.evidence) body.append(el('div', null, t('whyEvidence') + ':'), el('ul', {class: 'hint'}, ...routing.evidence.targets.map((/** @type {any} */ e) => {
    const i = e.interval95 && interval(e.interval95), reasons = e.reasons.length ? e.reasons : e.status.startsWith('meets') || e.status === 'insufficient_evidence' || e.status === 'below_threshold' ? [e.status] : [];
    return el('li', null, `${modelLabel(e)}${i ? ` · %95: ${i.lo}–${i.hi}%` : ''}${reasons.length ? ' — ' + reasons.map((/** @type {string} */ x) => t('why.' + (x === 'meets_preference' ? 'meets_threshold' : x))).join(', ') : ''}`);
  })));
  if (context.omittedTurns || context.omittedDocumentParts) line(context.dropped ? t('ctxDropped') : t('ctxOmitted', {turns: context.omittedTurns, docs: context.omittedDocumentParts}));
  if (context.documentClipped) line(t('ctxClipped'));
  return el('details', {class: 'fold'}, el('summary', null, t('why')), body);
}
/** @param {any} out @param {string} question */
function judgeBox(out, question) {
  const answered = out.results.filter((/** @type {any} */ r) => r.completion === 'complete');
  if (answered.length < 2) return null;
  const busy = new Set(answered.map((/** @type {any} */ r) => r.provider));
  /** @type {import('./state.js').Model[]} */
  const options = [];
  for (const m of [...selected(), ...(state.prefs.models ?? []), ...state.me.models]) if (!busy.has(m.provider) && provider(m.provider).key !== 'missing' && !(state.prefs.localOnly && !provider(m.provider).local) && !options.some(o => sameModel(o, m))) options.push({provider: m.provider, model: m.model});
  const result = el('div', {role: 'status'}), box = el('div', {class: 'fold-body'}, el('h4', null, t('judge')), el('div', {class: 'hint'}, options.length ? t('judgeHint') : t('judgeNone')));
  if (options.length) {
    const pick = el('select', {'aria-label': t('judge')}, ...options.map((m, i) => el('option', {value: String(i)}, modelLabel(m))));
    const run = el('button', {class: 'btn', type: 'button', onclick: async () => {
      const judge = options[Number(pick.value)];
      run.disabled = true;
      try {
        const consent = provider(judge.provider).local ? undefined : await hooks.consentFor([judge.provider]);
        if (consent === null) { result.textContent = t('consentDenied'); return; }
        const body = {question, judge, candidates: answered.map((/** @type {any} */ r) => ({text: r.text, provider: r.provider, model: r.model})), localOnly: state.prefs.localOnly, ...(consent ? {consent} : {})};
        const plan = await api('POST', '/api/judge/plan', body);
        const done = await api('POST', '/api/judge', {...body, planId: plan.planId});
        const names = {judge: modelLabel(judge), model: done.preferred ? modelLabel(done.preferred) : ''};
        result.replaceChildren(el('div', null, done.status === 'advisory_verdict' ? t(done.preferred ? 'judgePrefers' : 'judgeTie', names) : t('judgeFailed', {why: reviewProblem(done.reason)})));
        if (done.rationale) result.append(renderMarkdown(done.labels.reduce((/** @type {string} */ s, /** @type {any} */ l) => s.replaceAll(l.label, modelLabel(l)), done.rationale)));
        if (done.synthesis?.trim()) result.append(el('h4', null, t('judgeSummary')), renderMarkdown(done.synthesis));
        result.append(metrics({latencyMs: done.latencyMs, inputTokens: null, outputTokens: null, local: provider(judge.provider).local, observedUsd: done.cost.observedUsd, estimatedUsd: done.cost.estimatedUsd}));
        await hooks.refresh();
      } catch (e) { result.textContent = explain(e, p => provider(p).label); } finally { run.disabled = false; }
    }}, t('judgeRun'));
    box.append(el('div', {class: 'judge-row'}, pick, run), result);
  }
  return box;
}
/** @param {any} out @param {string} question @param {(r: any) => void} choose */
function compare(out, question, choose) {
  const cards = el('div', {class: 'compare'}, ...out.results.map((/** @type {any} */ r) => {
    const won = out.answer && sameModel(r, out.answer);
    const status = r.status === 'not_called' ? el('span', {class: 'tag'}, t('notCalled')) : r.status === 'error' ? el('span', {class: 'tag bad'}, t('failed')) : r.completion === 'complete' ? null : el('span', {class: 'tag warn'}, t('truncated'));
    return el('div', {class: 'compare-card' + (won ? ' chosen' : ''), dataset: {model: keyOf(r)}},
      el('div', {class: 'compare-head'}, el('span', {class: 'provider-dot ' + r.provider}), modelLabel(r), won && el('span', {class: 'tag good'}, t('chosen')), status, r.attempts > 1 && el('span', {class: 'tag'}, t('attempts', {n: r.attempts}))),
      r.status === 'ok' ? el('div', {class: 'text bubble-text'}, renderMarkdown(r.text)) : el('div', {class: r.status === 'error' ? 'problem' : 'hint'}, r.status === 'error' ? failure(r) : skipReason(r)),
      r.status !== 'not_called' && metrics(r),
      r.status === 'ok' && trust({...r, task: out.routing.task, difficulty: out.routing.difficulty}),
      ...r.similarTo.map((/** @type {any} */ s) => el('div', {class: 'hint', title: t('similarityNote')}, t('similarity', {model: modelLabel(s), p: Math.round(s.similarity * 100)}))),
      r.status === 'ok' && !won && el('button', {class: 'link-btn', type: 'button', onclick: () => choose(r)}, t('useThis')));
  }));
  return el('details', {class: 'fold compare-fold', open: !out.answer}, el('summary', null, t('compare', {n: out.results.length})), el('div', {class: 'fold-body'}, cards, judgeBox(out, question)));
}
/** @param {any} out A finished /api/chat reply. */
export const metaOf = out => {
  const r = out.results?.find((/** @type {any} */ x) => sameModel(x, out.answer)) ?? out;
  return {provider: out.answer.provider, model: out.answer.model, latencyMs: r.latencyMs, inputTokens: r.inputTokens, outputTokens: r.outputTokens, reasoningTokens: r.reasoningTokens ?? null, completion: r.completion, local: r.local ?? false,
    observedUsd: out.cost.observedUsd, estimatedUsd: out.cost.estimatedUsd, cached: out.cached === true, task: out.routing?.task ?? 'analysis', difficulty: out.routing?.difficulty ?? 'standard'};
};
/** @param {string} text @param {any} [meta] @param {{out: any, question: string, turn: import('./state.js').Turn}} [live] */
export function showAnswer(text, meta, live) {
  const bubble = el('div', {class: 'bubble'}, renderMarkdown(text));
  if (!meta) return add('ai', bubble);
  const badge = el('span'), trustBox = el('div'), voteBox = el('div');
  const head = () => {
    badge.className = 'model-badge ' + meta.provider;
    badge.textContent = modelLabel(meta);
    trustBox.replaceChildren(trust(meta));
    voteBox.replaceChildren(votes(meta));
  };
  head();
  /** @type {HTMLElement[]} */
  const parts = [bubble, el('div', {class: 'msg-meta'}, badge, meta.cached && el('span', {class: 'cached-badge'}, t('cached')), voteBox), metrics(meta), trustBox];
  if (live) {
    const {out, question, turn} = live;
    if (out.results?.length > 1) parts.push(el('div', {class: 'race-bar'}, ...out.results.filter((/** @type {any} */ r) => r.latencyMs !== null).map((/** @type {any} */ r) =>
      el('span', {class: 'race-item'}, el('span', {class: 'race-dot provider-dot ' + r.provider}), el('span', {class: sameModel(r, meta) ? 'race-winner' : ''}, `${modelLabel(r)} ${t('sec', {v: seconds(r.latencyMs)})}${r.status === 'error' ? ' ✕' : ''}`)))));
    parts.push(why(out));
    if (out.results?.length > 1) parts.push(compare(out, question, r => {
      turn.content = r.text;
      Object.assign(meta, {provider: r.provider, model: r.model, completion: r.completion, latencyMs: r.latencyMs, inputTokens: r.inputTokens, outputTokens: r.outputTokens, reasoningTokens: r.reasoningTokens, vote: undefined});
      bubble.replaceChildren(renderMarkdown(r.text));
      head();
      if (state.session !== -1) recordSession('');
      bubble.scrollIntoView({block: 'nearest'});
    }));
  }
  return add('ai', ...parts);
}
/** Every contacted model failed or stopped early. @param {any} out @param {string} question @param {(r: any) => void} choose */
export function showNoAnswer(out, question, choose) {
  const first = out.results?.find((/** @type {any} */ r) => r.status === 'error');
  const text = out.results ? t('noAnswer') + (first && out.results.length === 1 ? ' ' + failure(first) : '') : failure(out);
  return add('ai', el('div', {class: 'bubble', role: 'alert'}, el('p', null, '⚠️ ' + text)), ...(out.results ? [compare({...out, answer: null}, question, choose)] : []));
}
export function showStopped() { return add('ai', el('div', {class: 'bubble', role: 'status'}, el('p', null, t('stopped')))); }
/** @param {import('./state.js').Turn[]} history */
export function showHistory(history) {
  $('messages').replaceChildren(el('div', {class: 'msg-wrap'}));
  for (const m of history.slice(-MAX_SHOWN)) if (m.role === 'user') showUser(m.content); else showAnswer(m.content, m.meta);
}
