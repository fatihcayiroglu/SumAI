// @ts-check
import {createServer} from 'node:http';
import {loadConfig} from './config.mjs';
import {createApp} from './app.mjs';
import {release} from './engine.mjs';

const log = (/** @type {Record<string, unknown>} */ entry) => console.log(JSON.stringify({at: new Date().toISOString(), ...entry}));

export async function start(env = process.env) {
  const config = loadConfig(env), web = createApp({config, log});
  const server = createServer(web.app);
  server.headersTimeout = 15_000;
  server.requestTimeout = 60_000;
  await new Promise((resolve, reject) => { server.once('error', reject); server.listen(config.port, config.host, () => resolve(undefined)); });
  const address = /** @type {import('node:net').AddressInfo} */ (server.address());
  log({event: 'started', url: `http://${config.host}:${address.port}`, engine: release.version, auth: config.authMode, operatorKeys: Object.keys(config.operatorKeys).length, keyStorage: config.vaultKey ? 'encrypted' : 'memory'});
  if (config.ollamaUrl && !/^http:\/\/(localhost|127\.0\.0\.1):11434\/api\/chat$/.test(config.ollamaUrl)) log({event: 'warning', code: 'ollama_url_ignored', detail: 'RC103 only contacts Ollama at http://127.0.0.1:11434'});
  if (config.production && !config.vaultKey) log({event: 'warning', code: 'vault_key_missing', detail: 'User API keys are kept in memory only; set SUMAI_VAULT_KEY to store them encrypted'});
  let stopping = false;
  const stop = async () => {
    if (stopping) return;
    stopping = true;
    const force = setTimeout(() => process.exit(1), 10_000);
    force.unref();
    server.close();
    await web.close();
    server.closeIdleConnections();
    log({event: 'stopped'});
  };
  process.once('SIGTERM', stop);
  process.once('SIGINT', stop);
  return {server, web, config, stop};
}
