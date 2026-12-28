// @ts-check
// Minimal bounded ZIP reader for DOCX/PPTX text parts. Every size is checked before and
// during inflation, so a small upload cannot expand without limit.
import {inflateRawSync} from 'node:zlib';

const bad = () => Object.assign(new Error('document_unreadable'), {code: 'document_unreadable'});
const MAX_ENTRIES = 5000;
/** @param {Buffer} data @param {(name: string) => boolean} wanted @param {number} maxBytes */
export function readZip(data, wanted, maxBytes) {
  let end = -1;
  for (let i = data.length - 22; i >= Math.max(0, data.length - 22 - 65_535); i--) if (data.readUInt32LE(i) === 0x06054b50) { end = i; break; }
  if (end < 0) throw bad();
  const count = data.readUInt16LE(end + 10);
  let at = data.readUInt32LE(end + 16), total = 0;
  if (count > MAX_ENTRIES) throw bad();
  /** @type {Map<string, Buffer>} */
  const files = new Map();
  for (let i = 0; i < count; i++) {
    if (at + 46 > data.length || data.readUInt32LE(at) !== 0x02014b50) throw bad();
    const flags = data.readUInt16LE(at + 8), method = data.readUInt16LE(at + 10), packed = data.readUInt32LE(at + 20), size = data.readUInt32LE(at + 24);
    const nameLength = data.readUInt16LE(at + 28), local = data.readUInt32LE(at + 42);
    const name = data.toString('utf8', at + 46, at + 46 + nameLength);
    at += 46 + nameLength + data.readUInt16LE(at + 30) + data.readUInt16LE(at + 32);
    if (!wanted(name)) continue;
    if (flags & 1 || ![0, 8].includes(method) || local + 30 > data.length || data.readUInt32LE(local) !== 0x04034b50) throw bad();
    const start = local + 30 + data.readUInt16LE(local + 26) + data.readUInt16LE(local + 28);
    const room = maxBytes - total;
    if (start + packed > data.length || size > room || room <= 0) throw Object.assign(bad(), {code: 'document_too_large'});
    const raw = data.subarray(start, start + packed);
    let content;
    try { content = method === 0 ? raw : inflateRawSync(raw, {maxOutputLength: room}); } catch { throw bad(); }
    total += content.length;
    files.set(name, content);
  }
  return files;
}
