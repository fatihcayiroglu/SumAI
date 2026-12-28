// @ts-check
// Firebase ID tokens are verified here, on the server. The browser's own claim about
// who the user is (the old `userId` field) is never trusted.
import {createPublicKey, verify as verifySignature} from 'node:crypto';
import {AppError} from './errors.mjs';

const JWKS_URL = 'https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com';
const SKEW_SECONDS = 60;
const unauthorized = () => new AppError('unauthenticated', 401);

/** Google's signing keys, cached for as long as Google says they are valid. */
export function googleKeySource({fetcher = fetch, now = Date.now} = {}) {
  /** @type {Map<string, import('node:crypto').KeyObject>} */
  let keys = new Map();
  let expiresAt = 0, retryAt = 0;
  /** @type {Promise<void> | null} */
  let pending = null;
  async function refresh() {
    const response = await fetcher(JWKS_URL, {redirect: 'error', signal: AbortSignal.timeout(5000)});
    if (!response.ok) throw new Error('jwks_unavailable');
    const body = await response.json();
    const next = new Map();
    for (const jwk of Array.isArray(body?.keys) ? body.keys : []) {
      if (jwk?.kty === 'RSA' && typeof jwk.kid === 'string') next.set(jwk.kid, createPublicKey({key: jwk, format: 'jwk'}));
    }
    if (!next.size) throw new Error('jwks_unavailable');
    const maxAge = Number(/max-age=(\d+)/.exec(response.headers.get('cache-control') ?? '')?.[1] ?? 3600);
    keys = next;
    expiresAt = now() + Math.min(Math.max(maxAge, 60), 86_400) * 1000;
  }
  return async (/** @type {string} */ kid) => {
    // An unknown kid may mean a rotation, but must not let a caller force a fetch per request.
    if ((now() >= expiresAt || !keys.has(kid)) && now() >= retryAt) {
      retryAt = now() + 10_000;
      pending ??= refresh().finally(() => { pending = null; });
    }
    if (pending) await pending.catch(() => { if (now() >= expiresAt) throw new AppError('auth_unavailable', 503); });
    if (now() >= expiresAt) throw new AppError('auth_unavailable', 503);
    return keys.get(kid) ?? null;
  };
}

/** @param {string} part */
function decode(part) {
  const value = JSON.parse(Buffer.from(part, 'base64url').toString('utf8'));
  if (value === null || typeof value !== 'object' || Array.isArray(value)) throw unauthorized();
  return value;
}
/**
 * @param {string} token
 * @param {{projectId: string, keyFor: (kid: string) => Promise<import('node:crypto').KeyObject | null>, now?: () => number}} options
 */
export async function verifyFirebaseToken(token, {projectId, keyFor, now = Date.now}) {
  if (token.length > 8192) throw unauthorized();
  const parts = token.split('.');
  if (parts.length !== 3 || parts.some(p => !/^[A-Za-z0-9_-]+$/.test(p))) throw unauthorized();
  let header, claims;
  try { header = decode(parts[0]); claims = decode(parts[1]); } catch { throw unauthorized(); }
  if (header.alg !== 'RS256' || typeof header.kid !== 'string') throw unauthorized();
  const key = await keyFor(header.kid);
  if (!key || !verifySignature('RSA-SHA256', Buffer.from(parts[0] + '.' + parts[1]), key, Buffer.from(parts[2], 'base64url'))) throw unauthorized();
  const t = Math.floor(now() / 1000);
  const uid = claims.sub;
  if (claims.aud !== projectId || claims.iss !== `https://securetoken.google.com/${projectId}` ||
    typeof uid !== 'string' || !uid || uid.length > 128 ||
    !Number.isFinite(claims.exp) || claims.exp <= t - SKEW_SECONDS ||
    !Number.isFinite(claims.iat) || claims.iat > t + SKEW_SECONDS ||
    !Number.isFinite(claims.auth_time) || claims.auth_time > t + SKEW_SECONDS) throw unauthorized();
  return uid;
}

/**
 * @param {import('./config.mjs').Config} config
 * @param {{keyFor?: (kid: string) => Promise<import('node:crypto').KeyObject | null>, now?: () => number}} [deps]
 * @returns {import('express').RequestHandler}
 */
export function authenticate(config, {keyFor = googleKeySource(), now = Date.now} = {}) {
  return async (req, res, next) => {
    if (config.authMode === 'local') { res.locals.uid = 'local-user'; next(); return; }
    const match = /^Bearer ([^\s]+)$/.exec(req.get('authorization') ?? '');
    if (!match) throw unauthorized();
    res.locals.uid = await verifyFirebaseToken(match[1], {projectId: config.firebaseProjectId, keyFor, now});
    next();
  };
}
