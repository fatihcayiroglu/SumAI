import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,rm,readdir,readFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {writePair} from '../scripts/evidence-run.mjs';
import {validateEvidencePair} from '../scripts/evidence-pair.mjs';
import {release} from '../scripts/release-info.mjs';
import {assessRetention,policy} from '../scripts/memory-gate.mjs';
const env={platform:'linux',node:'22.24.0',arch:'x64'};
const integrity={status:'integrity_ok',files:126,manifestSha256:'a'.repeat(64)};
function fixture(){
 const samples=Array.from({length:11},(_,n)=>({round:n*100,heapUsed:10000000,arrayBuffers:100000,external:1000000,rss:100000000}));
 const preflight={status:'offline_preflight_pass',version:release.version,integrity:{...integrity},environment:{...env},regression:{tests:release.testCount,pass:release.testCount,fail:0,cancelled:0,skipped:0,todo:0},localPlan:'planned_not_run',liveProviders:'not_run',agentHosts:'not_run',marketplace:'not_verified'};
 const memory={...assessRetention(samples),version:release.version,integrity:{...integrity},platform:env.platform,arch:env.arch,runtime:'v'+env.node,rounds:1000,calls:6000,peakConcurrent:2,responseCharacters:85000,policy:{...policy},samples};
 return {preflight,memory};
}
async function dir(t){const root=await mkdtemp(join(tmpdir(),'sumai-evidence-write-'));t.after(()=>rm(root,{recursive:true,force:true}));return {root,out:join(root,'pair')};}
for(const [name,alter] of [
 ['preflight serialization changes test count',r=>{r.preflight.toJSON=()=>({...r.preflight,regression:{...r.preflight.regression,tests:0}});}],
 ['memory serialization changes call count',r=>{r.memory.toJSON=()=>({...r.memory,calls:0});}],
 ['nested report serialization changes manifest',r=>{r.preflight.integrity.toJSON=()=>({...r.preflight.integrity,manifestSha256:'b'.repeat(64)});}],
 ['nested sample serialization changes measured retention',r=>{for(const s of r.memory.samples.slice(8))s.toJSON=()=>({...s,heapUsed:999999999});}],
 ['serialization replaces local-only status',r=>{r.preflight.toJSON=()=>({...r.preflight,liveProviders:'pass'});}],
])test(name,async t=>{const d=await dir(t),r=fixture();alter(r);await assert.rejects(writePair(d.out,r.preflight,r.memory,integrity,env));assert.deepEqual(await readdir(d.root),[]);});
test('persisted plain JSON matches acceptance result',async t=>{const d=await dir(t),r=fixture();const result=await writePair(d.out,r.preflight,r.memory,integrity,env);const p=JSON.parse(await readFile(join(d.out,'preflight.json'),'utf8')),m=JSON.parse(await readFile(join(d.out,'memory.json'),'utf8'));assert.deepEqual(validateEvidencePair(p,m,integrity),result);});
