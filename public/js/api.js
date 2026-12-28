// @ts-check
import {t, has} from './i18n.js';

export class ApiError extends Error {
  /** @param {string} code @param {number} status @param {Record<string, any>} [details] */
  constructor(code, status, details = {}) { super(code); this.code = code; this.status = status; this.details = details; }
}
/** @type {(force?: boolean) => Promise<string | null>} */
let tokenSource = async () => null;
/** @param {typeof tokenSource} source */
export const useTokens = source => { tokenSource = source; };

/** @param {string} method @param {string} path @param {any} [body] @param {{signal?: AbortSignal}} [options] @returns {Promise<any>} */
export async function api(method, path, body, {signal} = {}) {
  const attempt = async (/** @type {boolean} */ fresh) => {
    const token = await tokenSource(fresh), form = body instanceof FormData;
    return fetch(path, {method, credentials: 'omit', cache: 'no-store', signal, headers: {...(token ? {Authorization: 'Bearer ' + token} : {}), ...(body !== undefined && !form ? {'Content-Type': 'application/json'} : {})},
      ...(body === undefined ? {} : {body: form ? body : JSON.stringify(body)})});
  };
  let response;
  try {
    response = await attempt(false);
    // An expired ID token is refused before any work starts, so one retry with a fresh one is safe.
    if (response.status === 401) response = await attempt(true);
  } catch (error) {
    if (signal?.aborted) throw new ApiError('cancelled', 0);
    throw error instanceof ApiError ? error : new ApiError('network', 0);
  }
  let data = null;
  try { data = await response.json(); } catch { if (signal?.aborted) throw new ApiError('cancelled', 0); }
  if (!response.ok) throw new ApiError(typeof data?.error === 'string' ? data.error : 'http_' + response.status, response.status, data?.details);
  if (data === null) throw new ApiError('network', 0);
  return data;
}
/** @param {unknown} error @param {(provider: string) => string} [providerName] */
export function explain(error, providerName = p => p) {
  if (!(error instanceof ApiError)) { console.error(error); return t('errDefault', {code: 'client'}); }
  if (error.code === 'network') return t('connErr');
  if (error.code === 'cancelled') return t('stopped');
  // Engine codes such as missing_or_invalid_key_openai name the provider in the code.
  const key = /^missing_or_invalid_key_([a-z]+)$/.exec(error.code);
  const code = key ? 'missing_api_key' : /^missing_or_invalid_model_/.test(error.code) ? 'invalid_model' : error.code;
  const text = has('err.' + code) ? t('err.' + code, {provider: providerName(key?.[1] ?? error.details?.provider ?? '')}) : t('errDefault', {code});
  return error.details?.retryAfterSeconds ? `${text} ${t('retryAfter', {n: error.details.retryAfterSeconds})}` : text;
}
