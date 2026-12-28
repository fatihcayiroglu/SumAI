// @ts-check
/** Builds an element. Children are nodes or plain text, so text can never become markup.
 * @template {keyof HTMLElementTagNameMap} K
 * @param {K} tag @param {Record<string, any> | null} [props] @param {...(Node | string | null | undefined | false)} children
 * @returns {HTMLElementTagNameMap[K]} */
export function el(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props ?? {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key === 'dataset') Object.assign(node.dataset, value);
    else if (key in node && !['list', 'form'].includes(key)) /** @type {any} */ (node)[key] = value;
    else node.setAttribute(key, value === true ? '' : String(value));
  }
  for (const child of children) if (child !== null && child !== undefined && child !== false) node.append(child);
  return node;
}
/** @param {string} id @returns {any} */
export const $ = id => document.getElementById(id);

/** @type {ReturnType<typeof setTimeout> | undefined} */
let toastTimer;
/** @param {string} text */
export function toast(text) {
  const box = $('toast');
  box.textContent = text;
  box.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, 5000);
}
/** @typedef {{label: string, value: string, kind?: string}} DialogAction */
/** A modal that resolves to the pressed button's value, or null when dismissed.
 * @param {{title: string, body: (Node | string)[], actions: DialogAction[], small?: boolean}} options @returns {Promise<string | null>} */
export function ask({title, body, actions, small = true}) {
  return new Promise(resolve => {
    const box = el('dialog', {class: small ? 'small' : '', 'aria-label': title},
      el('div', {class: 'dlg-head'}, el('h2', null, title)), el('div', {class: 'dlg-body'}, ...body),
      el('div', {class: 'dlg-foot'}, ...actions.map(a => el('button', {class: 'btn ' + (a.kind ?? ''), type: 'button', dataset: {action: a.value}, onclick: () => box.close(a.value)}, a.label))));
    box.addEventListener('close', () => { box.remove(); resolve(box.returnValue || null); });
    document.body.append(box);
    box.showModal();
  });
}
