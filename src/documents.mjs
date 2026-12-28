// @ts-check
import {Worker} from 'node:worker_threads';
import {extname} from 'node:path';
import {AppError} from './errors.mjs';

const KINDS = ['pdf', 'txt', 'docx', 'pptx'];
/** Decides by content, not by the declared type. @param {Buffer} data @param {string} filename */
export function documentKind(data, filename) {
  const kind = extname(filename).toLowerCase().slice(1);
  if (!KINDS.includes(kind)) throw new AppError('unsupported_file', 415);
  const isPdf = data.subarray(0, 1024).includes('%PDF-'), isZip = data.length > 4 && data.readUInt32LE(0) === 0x04034b50;
  if (kind === 'pdf' ? !isPdf : kind === 'txt' ? isPdf || isZip : !isZip) throw new AppError('unsupported_file', 415);
  return kind;
}
/** @param {Buffer} data @returns {string | null} */
export function imageMime(data) {
  if (data.length < 12) return null;
  if (data[0] === 0xff && data[1] === 0xd8 && data[2] === 0xff) return 'image/jpeg';
  if (data.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) return 'image/png';
  if (['GIF87a', 'GIF89a'].includes(data.toString('latin1', 0, 6))) return 'image/gif';
  if (data.toString('latin1', 0, 4) === 'RIFF' && data.toString('latin1', 8, 12) === 'WEBP') return 'image/webp';
  return null;
}
/** @param {Buffer} data @param {string} filename @param {{timeoutMs?: number}} [options] @returns {Promise<{text: string, truncated: boolean}>} */
export function extractDocument(data, filename, {timeoutMs = 20_000} = {}) {
  const kind = documentKind(data, filename);
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('./document-worker.mjs', import.meta.url), {workerData: {data, kind}, env: {}, stdout: true, stderr: true, resourceLimits: {maxOldGenerationSizeMb: 256, maxYoungGenerationSizeMb: 32, stackSizeMb: 4}});
    const timer = setTimeout(() => finish(() => reject(new AppError('document_timeout', 422))), timeoutMs);
    let done = false;
    const finish = (/** @type {() => void} */ settle) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      void worker.terminate();
      settle();
    };
    worker.once('message', m => finish(() => m.error ? reject(new AppError(m.error, 422)) : resolve({text: m.text, truncated: m.truncated})));
    worker.once('error', () => finish(() => reject(new AppError('document_unreadable', 422))));
    worker.once('exit', () => finish(() => reject(new AppError('document_unreadable', 422))));
  });
}
