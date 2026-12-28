import test from 'node:test';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import {hostLifecycle} from '../scripts/host-lifecycle.mjs';
import {verifyPackage} from '../scripts/integrity.mjs';
import {release} from '../scripts/release-info.mjs';
const root=fileURLToPath(new URL('../',import.meta.url)),script=fileURLToPath(new URL('../scripts/host-lifecycle.mjs',import.meta.url));
test('all three temporary host layouts complete lifecycle with current release identity',async()=>{
 const result=await hostLifecycle();assert.equal(result.status,'offline_host_lifecycle_pass');assert.equal(result.version,release.version);
 assert.equal(result.manifestSha256,(await verifyPackage(root)).manifestSha256);
 assert.deepEqual(result.results.map(r=>r.host),['claude-code','codex','cursor']);
 for(const r of result.results){assert.equal(Object.keys(r.checks).length,11);assert.ok(Object.values(r.checks).every(x=>x==='pass'));}
 assert.equal(result.hostExecution,'not_run');assert.equal(result.liveProviders,'not_run');
});
test('lifecycle CLI refuses user project argument',()=>{
 const r=spawnSync(process.execPath,[script,'--execute'],{encoding:'utf8',timeout:15000});
 assert.ifError(r.error);assert.equal(r.status,1);assert.deepEqual(JSON.parse(r.stdout),{status:'error',error:'host_lifecycle_failed'});
});
