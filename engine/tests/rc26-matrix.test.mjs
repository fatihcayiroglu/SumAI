import test from 'node:test';
import assert from 'node:assert/strict';
import {release} from '../scripts/release-info.mjs';
import {validateEvidenceMatrix,matrixPlatforms,matrixRuntimes} from '../scripts/evidence-matrix.mjs';
import {assessRetention,policy} from '../scripts/memory-gate.mjs';
const integrity={status:'integrity_ok',files:78,manifestSha256:'a'.repeat(64)};
function fixture(){return matrixPlatforms.flatMap(platform=>matrixRuntimes.map(node=>{
 const arch=platform==='darwin'?'arm64':'x64';
 const samples=Array.from({length:11},(_,n)=>({round:n*100,heapUsed:10000000,arrayBuffers:100000,external:1000000,rss:100000000}));
 return {preflight:{status:'offline_preflight_pass',version:release.version,integrity:{...integrity},environment:{platform,arch,node},regression:{tests:release.testCount,pass:release.testCount,fail:0,cancelled:0,skipped:0,todo:0},localPlan:'planned_not_run',liveProviders:'not_run',agentHosts:'not_run',marketplace:'not_verified'},memory:{...assessRetention(samples),version:release.version,integrity:{...integrity},platform,arch,runtime:'v'+node,rounds:1000,calls:6000,peakConcurrent:2,responseCharacters:85000,policy:{...policy},samples}};
}));}
test('nine pairs in any order yield exact totals and canonical order',()=>{const f=fixture();const r=validateEvidenceMatrix(f.reverse(),integrity);assert.equal(r.status,'offline_matrix_consistency_pass');assert.equal(r.tests,release.testCount*9);assert.equal(r.calls,54000);assert.deepEqual(r.environments.map(e=>e.platform),matrixPlatforms.flatMap(p=>[p,p,p]));assert.equal(r.liveProviders,'not_run');assert.equal(r.agentHosts,'not_run');});
for(const [name,change] of [
 ['missing pair',f=>f.pop()],['extra pair',f=>f.push(f[0])],['duplicate environment',f=>f[8]=f[0]],
 ['different patch version',f=>{f[0].preflight.environment.node='22.16.0';f[0].memory.runtime='v22.16.0';}],
 ['unsupported platform',f=>{f[0].preflight.environment.platform='freebsd';f[0].memory.platform='freebsd';}],
 ['different manifest',f=>f[2].memory.integrity.manifestSha256='b'.repeat(64)],
 ['old report',f=>f[0].preflight.version='1.0-rc25'],['failed regression',f=>f[4].preflight.regression.fail=1],
 ['skipped regression',f=>f[4].preflight.regression.skipped=1],['wrong architecture',f=>f[1].memory.arch='arm64'],
 ['bad retention',f=>f[6].memory.samples.slice(8).forEach(s=>s.heapUsed+=9000000)],
 ['forged live status',f=>f[0].preflight.liveProviders='pass'],['extra field',f=>f[0].extra=true],['null pair',f=>f[0]=null]
])test('rejects '+name,()=>{const f=fixture();change(f);assert.throws(()=>validateEvidenceMatrix(f,integrity));});
