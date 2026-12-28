import {test} from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {mkdtempSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

const root = fileURLToPath(new URL('../..', import.meta.url));
const run = env => spawn(process.execPath, ['server.js'], {cwd: root, env: {PATH: process.env.PATH, PORT: '0', HOST: '127.0.0.1', ...env}});

test('npm start serves the site in production mode and stops cleanly', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'sumai-start-')), child = run({NODE_ENV: 'production', SUMAI_DATA_DIR: dir});
  t.after(() => { child.kill('SIGKILL'); rmSync(dir, {recursive: true, force: true}); });
  let out = '', errors = '';
  child.stderr.on('data', d => { errors += d; });
  child.stdout.on('data', d => { out += d; });
  while (!out.includes('"started"')) { assert.equal(child.exitCode, null, errors); await new Promise(r => setTimeout(r, 20)); }
  const {url} = JSON.parse(out.split('\n').find(l => l.includes('"started"')));
  assert.deepEqual(await (await fetch(url + '/healthz')).json(), {status: 'ok', engine: '1.0-rc103'});
  assert.match(await (await fetch(url + '/')).text(), /SumAI/);
  assert.equal((await fetch(url + '/api/me')).status, 401);
  child.kill('SIGTERM');
  const [code] = await once(child, 'exit');
  assert.equal(code, 0);
  assert.equal(errors, '');
});
test('an unsafe configuration does not start', async () => {
  const child = run({SUMAI_AUTH_MODE: 'local', HOST: '0.0.0.0'}), [code] = await once(child, 'exit');
  assert.equal(code, 1);
});
