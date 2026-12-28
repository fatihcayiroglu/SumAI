// @ts-check
// Errors that reach the browser carry a code only. Messages, stacks and provider
// bodies stay on the server, so they can never leak keys, prompts or paths.
export class AppError extends Error {
  /** @param {string} code @param {number} [status] @param {Record<string, unknown>} [details] */
  constructor(code, status = 400, details) {
    super(code);
    this.code = code;
    this.status = status;
    this.details = details;
  }
}
const SAFE_CODE = /^[a-z][a-z0-9_]{1,63}$/;
/** @param {unknown} error @returns {string | null} */
export function safeCode(error) {
  if (error === null || typeof error !== 'object') return null;
  const d = Object.getOwnPropertyDescriptor(error, 'code');
  return d && typeof d.value === 'string' && SAFE_CODE.test(d.value) ? d.value : null;
}
