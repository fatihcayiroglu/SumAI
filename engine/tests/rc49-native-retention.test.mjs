import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {runRetentionFixture} from '../scripts/memory-gate.mjs';
const moduleUrl=new URL('../scripts/memory-gate.mjs',import.meta.url).href;
for(const mode of ['fetch','native'])test(`${mode} retention fixture samples real loopback traffic`,()=>{
  const code=`import {runRetentionFixture} from ${JSON.stringify(moduleUrl)}; console.log(JSON.stringify(await runRetentionFixture(${JSON.stringify(mode)},{rounds:4,interval:2})));`;
  const r=spawnSync(process.execPath,['--expose-gc','--input-type=module','-e',code],{encoding:'utf8',timeout:30000,maxBuffer:100000});
  assert.equal(r.status,0,r.stderr);const v=JSON.parse(r.stdout);
  assert.equal(v.rounds,4);assert.equal(v.calls,24);assert.equal(v.peakConcurrent,2);assert.equal(v.responseCharacters,85000);
  assert.deepEqual(v.samples.map(s=>s.round),[0,2,4]);
  for(const s of v.samples)for(const k of ['heapUsed','arrayBuffers','external','rss'])assert.ok(Number.isSafeInteger(s[k])&&s[k]>=0,k);
  assert.ok(v.p50Ms>0&&v.p95Ms>=v.p50Ms);
});
test('retention fixture rejects unknown transport before network',async()=>{await assert.rejects(runRetentionFixture('external'),/invalid_fixture_options/);});
test('retention fixture rejects invalid sampling schedules',async()=>{
  for(const options of [{rounds:0},{rounds:1001},{rounds:3,interval:2},{rounds:3,interval:0},{rounds:3,interval:4},{rounds:3,interval:1.5},{rounds:'3',interval:1}])await assert.rejects(runRetentionFixture('native',options),/invalid_fixture_options/);
});
test('native fixture requires explicitly exposed GC',()=>{
  const code=`import {runRetentionFixture} from ${JSON.stringify(moduleUrl)}; try{await runRetentionFixture('native',{rounds:1,interval:1});process.exitCode=2;}catch(e){console.log(e.message);}`;
  const r=spawnSync(process.execPath,['--input-type=module','-e',code],{encoding:'utf8',timeout:30000,env:{...process.env,NODE_OPTIONS:''}});
  assert.equal(r.status,0,r.stderr);assert.equal(r.stdout.trim(),'gc_required');
});
