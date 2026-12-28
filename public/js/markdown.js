// @ts-check
// A small Markdown subset rendered straight to DOM nodes. Model output is untrusted, so no
// HTML string is ever parsed: a "<script>" in an answer is shown as those characters.
import {el} from './dom.js';

const INLINE = /`([^`\n]+)`|\*\*([^\n]+?)\*\*|\*([^*\s][^*\n]*?)\*|\[([^\]\n]{1,300})\]\((https:\/\/[^\s)]{1,2000})\)/g;
/** @param {string} text @param {Node} into */
function inline(text, into) {
  let at = 0;
  for (const m of text.matchAll(INLINE)) {
    if (m.index > at) into.appendChild(document.createTextNode(text.slice(at, m.index)));
    if (m[1] !== undefined) into.appendChild(el('code', null, m[1]));
    else if (m[2] !== undefined) into.appendChild(el('strong', null, m[2]));
    else if (m[3] !== undefined) into.appendChild(el('em', null, m[3]));
    else into.appendChild(el('a', {href: m[5], target: '_blank', rel: 'noopener noreferrer nofollow', title: m[5]}, m[4]));
    at = m.index + m[0].length;
  }
  if (at < text.length) into.appendChild(document.createTextNode(text.slice(at)));
}
/** @param {'p' | 'h3' | 'h4' | 'li' | 'blockquote'} tag @param {string} text */
const block = (tag, text) => { const node = el(tag); inline(text, node); return node; };

/** @param {string} source @returns {DocumentFragment} */
export function renderMarkdown(source) {
  const out = document.createDocumentFragment(), lines = source.replace(/\r\n?/g, '\n').split('\n');
  let list = /** @type {HTMLElement | null} */ (null);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i], fence = /^\s*```/.test(line);
    const item = fence ? null : /^\s*(?:([-*•])|(\d{1,3})[.)])\s+(.+)$/.exec(line);
    if (!item) list = null;
    if (fence) {
      const code = [];
      while (++i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i]);
      out.append(el('pre', null, el('code', null, code.join('\n'))));
    } else if (item) {
      const tag = item[1] ? 'ul' : 'ol';
      if (!list || list.tagName.toLowerCase() !== tag) { list = tag === 'ol' ? el('ol', {start: Number(item[2])}) : el('ul'); out.append(list); }
      list.append(block('li', item[3]));
    } else {
      const heading = /^\s*(#{1,6})\s+(.+)$/.exec(line), quote = /^\s*>\s?(.*)$/.exec(line);
      if (heading) out.append(block(heading[1].length < 3 ? 'h3' : 'h4', heading[2]));
      else if (quote) out.append(block('blockquote', quote[1]));
      else if (line.trim()) out.append(block('p', line));
    }
  }
  return out;
}
