import test from 'node:test';
import assert from 'node:assert/strict';
import {release} from '../scripts/release-info.mjs';
import {validateEvidencePair} from '../scripts/evidence-pair.mjs';
import {assessRetention,policy} from '../scripts/memory-gate.mjs';
function fixture(){const i={status:'integrity_ok',files:78,manifestSha256:'a'.repeat(64)};const p={status:'offline_preflight_pass',version:release.version,integrity:{...i},environment:{platform:'linux',arch:'x64',node:'26.15.0'},regression:{tests:release.testCount,pass:release.testCount,fail:0,cancelled:0,skipped:0,todo:0},localPlan:'planned_not_run',liveProviders:'not_run',agentHosts:'not_run',marketplace:'not_verified'};const samples=Array.from({length:11},(_,n)=>({round:n*100,heapUsed:10000000,arrayBuffers:100000,external:1000000,rss:100000000}));const m={...assessRetention(samples),version:release.version,integrity:{...i},platform:'linux',arch:'x64',runtime:'v26.15.0',rounds:1000,calls:6000,peakConcurrent:2,responseCharacters:85000,policy:{...policy},samples};return [p,m,i];}
test('consistent offline evidence passes without upgrading live claims',()=>{const r=validateEvidencePair(...fixture());assert.equal(r.status,'offline_evidence_pair_pass');assert.equal(r.tests,release.testCount);assert.equal(r.calls,6000);assert.equal(r.liveProviders,'not_run');});
for(const [label,mutate] of [
 ['old memory version',([p,m])=>m.version='1.0-rc16'],
 ['old regression version',([p])=>p.version='1.0-rc24'],
 ['different package',([p,m])=>m.integrity.manifestSha256='b'.repeat(64)],
 ['different file count',([p])=>p.integrity.files--],
 ['missing trusted digest',([p,m,i])=>delete i.manifestSha256],
 ['skipped test',([p])=>p.regression.skipped=1],
 ['wrong test count',([p])=>p.regression.tests--],
 ['runtime mismatch',([p,m])=>m.runtime='v24.24.0'],
 ['different architecture',([p,m])=>m.arch='arm64'],
 ['tampered threshold',([p,m])=>m.policy.heapGrowthBytes++],
 ['tampered sample',([p,m])=>m.samples.slice(8).forEach(s=>s.heapUsed+=9000000)]
])test('rejects '+label,()=>{const f=fixture();mutate(f);assert.throws(()=>validateEvidencePair(...f));});
