// @ts-check
// Runs in its own thread with a memory ceiling and a deadline set by documents.mjs.
import {parentPort, workerData} from 'node:worker_threads';
import {readZip} from './zip.mjs';

const MAX_CHARS = 400_000, MAX_XML = 60_000_000;
const fail = (/** @type {string} */ code) => Object.assign(new Error(code), {code});
/** @type {Record<string, string>} */
const ENTITIES = {amp: '&', lt: '<', gt: '>', quot: '"', apos: "'"};
/** Text of an Office XML part: paragraphs become lines, all other tags vanish. @param {string} xml */
export function officeText(xml) {
  const body = xml.replace(/<w:(?:instrText|delText)\b[^<>]*>[^<]*<\/w:(?:instrText|delText)>/g, '');
  return body.replace(/<(?:w:tab|a:tab)\b[^<>]*>/g, '\t').replace(/<(?:w:br|a:br|w:cr)\b[^<>]*>|<\/(?:w:p|a:p|w:tr|a:tr)>/g, '\n').replace(/<[^<>]*>/g, '')
    .replace(/&(?:#(\d{1,7})|#x([0-9a-fA-F]{1,6})|(amp|lt|gt|quot|apos));/g, (_, dec, hex, name) => {
      if (name) return ENTITIES[name];
      const n = dec ? Number(dec) : parseInt(hex, 16);
      return n > 0 && n <= 0x10ffff && !(n >= 0xd800 && n <= 0xdfff) ? String.fromCodePoint(n) : '';
    });
}
/** @param {Buffer} data @param {string} kind */
export async function extract(data, kind) {
  if (kind === 'txt') {
    if (data.includes(0)) throw fail('document_unreadable');
    try { return new TextDecoder('utf-8', {fatal: true}).decode(data); } catch { return new TextDecoder('windows-1254').decode(data); }
  }
  if (kind === 'docx') {
    const part = readZip(data, n => n === 'word/document.xml', MAX_XML).get('word/document.xml');
    if (!part) throw fail('document_unreadable');
    return officeText(part.toString('utf8'));
  }
  if (kind === 'pptx') {
    const slides = readZip(data, n => /^ppt\/slides\/slide\d+\.xml$/.test(n), MAX_XML);
    if (!slides.size) throw fail('document_unreadable');
    const number = (/** @type {string} */ n) => Number(/\d+/.exec(n)?.[0]);
    return [...slides].sort((a, b) => number(a[0]) - number(b[0])).map(([n, x]) => `--- ${number(n)} ---\n` + officeText(x.toString('utf8'))).join('\n');
  }
  const {getDocument} = await import('pdfjs-dist/legacy/build/pdf.mjs');
  const task = getDocument({data: new Uint8Array(data), useSystemFonts: false, disableFontFace: true, stopAtErrors: false, verbosity: 0});
  try {
    const pdf = await task.promise, pages = [];
    let length = 0;
    for (let i = 1; i <= Math.min(pdf.numPages, 500) && length < MAX_CHARS; i++) {
      const page = await pdf.getPage(i), {items} = await page.getTextContent();
      const text = items.map((/** @type {any} */ x) => 'str' in x ? x.str + (x.hasEOL ? '\n' : '') : '').join('');
      pages.push(text);
      length += text.length;
      page.cleanup();
    }
    return pages.join('\n\n');
  } catch { throw fail('document_unreadable'); } finally { await task.destroy(); }
}
if (parentPort && workerData?.kind) {
  try {
    const text = (await extract(Buffer.from(workerData.data), workerData.kind)).replace(/\r\n?/g, '\n').replace(/[ \t]+\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
    if (!text) throw fail('document_has_no_text');
    parentPort.postMessage({text: text.slice(0, MAX_CHARS), truncated: text.length > MAX_CHARS});
  } catch (e) {
    const code = /** @type {any} */ (e)?.code;
    parentPort.postMessage({error: ['document_unreadable', 'document_too_large', 'document_has_no_text'].includes(code) ? code : 'document_unreadable'});
  }
}
