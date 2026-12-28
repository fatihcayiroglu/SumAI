// Test server with a FAKE provider transport. Nothing here contacts a real AI provider,
// so a passing test says nothing about a provider's live service.
import {createServer} from 'node:http';
import {createSign, generateKeyPairSync} from 'node:crypto';
import {mkdtempSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {loadConfig} from '../../src/config.mjs';
import {createApp} from '../../src/app.mjs';

export const KEYS = {openai: 'sk-test-openai-000111222', gemini: 'AIza-test-gemini-000111222', anthropic: 'sk-ant-test-000111222', deepseek: 'sk-test-deepseek-000111'};
const {publicKey, privateKey} = generateKeyPairSync('rsa', {modulusLength: 2048});
const b64 = value => Buffer.from(JSON.stringify(value)).toString('base64url');
export function token(uid, {claims = {}, header = {}, key = privateKey, nowMs = Date.now()} = {}) {
  const t = Math.floor(nowMs / 1000);
  const body = b64({alg: 'RS256', kid: 'k1', typ: 'JWT', ...header}) + '.' + b64({aud: 'sumai-a3051', iss: 'https://securetoken.google.com/sumai-a3051', sub: uid, iat: t - 5, auth_time: t - 5, exp: t + 3600, ...claims});
  return body + '.' + createSign('RSA-SHA256').update(body).sign(key).toString('base64url');
}

const json = (body, status = 200, headers = {}) => new Response(JSON.stringify(body), {status, headers: {'Content-Type': 'application/json', ...headers}});
/** Provider named by the request URL, and the user's prompt inside its body. */
export function identify(url, options) {
  const {hostname} = new URL(url), body = JSON.parse(options.body);
  const provider = hostname === 'api.openai.com' ? 'openai' : hostname === 'api.anthropic.com' ? 'anthropic' : hostname === 'generativelanguage.googleapis.com' ? 'gemini'
    : hostname === 'api.deepseek.com' ? 'deepseek' : ['127.0.0.1', 'localhost'].includes(hostname) ? 'ollama' : hostname;
  return {provider, body, text: JSON.stringify(body)};
}
/** A provider-shaped success reply. */
export function reply(provider, text, {input = 100, output = 20, finish} = {}) {
  if (provider === 'gemini') return json({candidates: [{content: {role: 'model', parts: [{text}]}, finishReason: finish ?? 'STOP'}], usageMetadata: {promptTokenCount: input, candidatesTokenCount: output, totalTokenCount: input + output}});
  if (provider === 'anthropic') return json({id: 'm', type: 'message', role: 'assistant', content: [{type: 'text', text}], stop_reason: finish ?? 'end_turn', usage: {input_tokens: input, output_tokens: output}});
  if (provider === 'ollama') return json({model: 'llama3', message: {role: 'assistant', content: text}, done: true, done_reason: finish ?? 'stop', prompt_eval_count: input, eval_count: output});
  return json({choices: [{index: 0, message: {role: 'assistant', content: text}, finish_reason: finish ?? 'stop'}], usage: {prompt_tokens: input, completion_tokens: output, total_tokens: input + output}});
}
export {json};
export const defaultHandler = ({provider}) => reply(provider, `${provider} cevabı`);

/** @param {{env?: Record<string, string>, handler?: Function, now?: () => number, mode?: 'firebase' | 'local'}} [options] */
export async function startServer({env = {}, handler = defaultHandler, now, mode = 'firebase', dir} = {}) {
  const dataDir = dir ?? mkdtempSync(join(tmpdir(), 'sumai-test-')), calls = [], logs = [];
  const config = {...loadConfig({SUMAI_AUTH_MODE: mode, SUMAI_DATA_DIR: dataDir, HOST: '127.0.0.1', PORT: '0', SUMAI_EXECUTE_PER_MINUTE: '100000', SUMAI_USER_PER_MINUTE: '100000', SUMAI_IP_PER_MINUTE: '100000', ...env}), legacyFile: join(dataDir, 'userdata.json')};
  const state = {handler};
  const fetcher = async (url, options) => {
    const call = {url: String(url), headers: {...options.headers}, signal: options.signal, ...identify(String(url), options)};
    calls.push(call);
    return state.handler(call);
  };
  const web = createApp({config, fetcher, ...(now ? {now} : {}), keyFor: async kid => kid === 'k1' ? publicKey : null, log: entry => logs.push(entry)});
  const server = createServer(web.app);
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const base = `http://127.0.0.1:${server.address().port}`;
  const client = uid => {
    const send = async (method, path, body, headers = {}) => {
      const response = await fetch(base + path, {method, headers: {...(uid && mode === 'firebase' ? {Authorization: `Bearer ${token(uid, {nowMs: now?.()})}`} : {}), ...(body && !(body instanceof FormData) ? {'Content-Type': 'application/json'} : {}), ...headers},
        body: body instanceof FormData ? body : body && JSON.stringify(body)});
      const text = await response.text();
      return {status: response.status, headers: response.headers, text, body: text.startsWith('{') ? JSON.parse(text) : null};
    };
    return {
      get: (path, headers) => send('GET', path, undefined, headers), post: (path, body, headers) => send('POST', path, body, headers),
      put: (path, body, headers) => send('PUT', path, body, headers), delete: path => send('DELETE', path), send,
      async keys(...providers) { for (const p of providers) await send('PUT', `/api/keys/${p}`, {key: KEYS[p]}); return this; },
      /** Plan then execute, as the page does. */
      async chat(body) {
        const plan = await send('POST', '/api/plan', body);
        if (plan.status !== 200) return {plan, status: plan.status, body: plan.body};
        return {plan, ...await send('POST', '/api/chat', {...body, planId: plan.body.planId})};
      },
    };
  };
  return {base, config, calls, logs, state, web, client, dataDir,
    async close({keep = false} = {}) { await web.close(); server.closeAllConnections(); await new Promise(resolve => server.close(resolve)); if (!keep) rmSync(dataDir, {recursive: true, force: true}); }};
}
export const target = {openai: {provider: 'openai', model: 'gpt-6-luna'}, gemini: {provider: 'gemini', model: 'gemini-3.5-flash-lite'}, anthropic: {provider: 'anthropic', model: 'claude-haiku-5-5'}, deepseek: {provider: 'deepseek', model: 'deepseek-flash'}, ollama: {provider: 'ollama', model: 'llama3'}};
export const consent = (...providers) => ({allowCloud: true, providers});
