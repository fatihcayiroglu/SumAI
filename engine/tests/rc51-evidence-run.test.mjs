import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,rm,readFile,readdir,writeFile,realpath} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {checkEnvironment,readChildReport,outputDirectory,writePair} from '../scripts/evidence-run.mjs';
import {matrixPlatforms,matrixRuntimes} from '../scripts/evidence-matrix.mjs';
import {assessRetention,policy} from '../scripts/memory-gate.mjs';
import {release} from '../scripts/release-info.mjs';
const e={platform:'linux',node:'22.24.0',arch:'x64'},name='linux-22.24.0';
const integrity={status:'integrity_ok',manifestSha256:'a'.repeat(64),files:117};
function reports(){
  const samples=Array.from({length:11},(_,n)=>({round:n*100,heapUsed:10000000,arrayBuffers:100000,external:1000000,rss:100000000}));
  return {preflight:{status:'offline_preflight_pass',version:release.version,integrity,environment:{...e},regression:{tests:release.testCount,pass:release.testCount,fail:0,cancelled:0,skipped:0,todo:0},localPlan:'planned_not_run',liveProviders:'not_run',agentHosts:'not_run',marketplace:'not_verified'},memory:{...assessRetention(samples),version:release.version,integrity,platform:e.platform,arch:e.arch,runtime:'v'+e.node,rounds:1000,calls:6000,peakConcurrent:2,responseCharacters:85000,policy:{...policy},samples}};
}
async function fixture(t){const base=await mkdtemp(join(tmpdir(),'sumai RC51 '));t.after(()=>rm(base,{recursive:true,force:true}));const root=join(base,'package'),reports=join(base,'reports');await mkdir(root);await mkdir(reports);return {base,root,reports,output:join(reports,name)};}
test('all nine pinned environments have exact artifact names',()=>{for(const platform of matrixPlatforms)for(const node of matrixRuntimes)assert.equal(checkEnvironment({platform,node,arch:'arm64'}),`${platform}-${node}`);});
test('unsupported runtime, platform and architecture fail before running',()=>{for(const v of [{...e,node:'22.16.0'},{...e,node:'27.0.0'},{...e,platform:'freebsd'},{...e,arch:'ia32'},null])assert.throws(()=>checkEnvironment(v));});
test('child report must be successful and bounded strict JSON',()=>{assert.deepEqual(readChildReport({status:0,stdout:'{"a":1}'}),{a:1});for(const r of [{status:1,stdout:'{}'},{status:null,stdout:'{}'},{status:0,error:new Error(),stdout:'{}'},{status:0,stdout:'{"a":1,"a":2}'},{status:0,stdout:'{"a":1e-400}'},{status:0,stdout:' '.repeat(100001)},{status:0,stdout:Buffer.from('{}')}])assert.throws(()=>readChildReport(r));});
test('output resolves to a fresh directory outside package',async t=>{const f=await fixture(t);assert.equal(await outputDirectory(f.root,f.output,e),join(await realpath(f.reports),name));assert.deepEqual(await readdir(f.reports),[]);});
test('rejects output inside the package',async t=>{const f=await fixture(t);await assert.rejects(outputDirectory(f.root,join(f.root,name),e));});
test('rejects wrong folder label or missing parent',async t=>{const f=await fixture(t);await assert.rejects(outputDirectory(f.root,join(f.reports,'win32-22.24.0'),e));await assert.rejects(outputDirectory(f.root,join(f.base,'absent',name),e));});
test('existing directory or file cannot be used for reports',async t=>{const f=await fixture(t);await mkdir(f.output);await assert.rejects(outputDirectory(f.root,f.output,e));await rm(f.output,{recursive:true});await writeFile(f.output,'keep');await assert.rejects(outputDirectory(f.root,f.output,e));assert.equal(await readFile(f.output,'utf8'),'keep');});
test('writes only a verified pair and returns offline consistency status',async t=>{const f=await fixture(t),r=reports();const result=await writePair(f.output,r.preflight,r.memory,integrity,e);assert.equal(result.status,'offline_evidence_pair_pass');assert.equal(result.tests,release.testCount);assert.equal(result.calls,6000);assert.equal(result.liveProviders,'not_run');assert.deepEqual((await readdir(f.output)).sort(),['memory.json','preflight.json']);for(const k of ['preflight','memory'])assert.deepEqual(JSON.parse(await readFile(join(f.output,k+'.json'),'utf8')),r[k]);});
test('invalid pair is never written',async t=>{const f=await fixture(t),r=reports();r.memory.calls=5999;await assert.rejects(writePair(f.output,r.preflight,r.memory,integrity,e));assert.deepEqual(await readdir(f.reports),[]);});
test('wrong environment is never written',async t=>{const f=await fixture(t),r=reports();await assert.rejects(writePair(f.output,r.preflight,r.memory,integrity,{...e,node:'24.24.0'}));assert.deepEqual(await readdir(f.reports),[]);});
test('oversized report is rejected before writing',async t=>{const f=await fixture(t),r=reports();r.preflight.extra='x'.repeat(100001);await assert.rejects(writePair(f.output,r.preflight,r.memory,integrity,e));assert.deepEqual(await readdir(f.reports),[]);});
test('exclusive output creation preserves previously written reports',async t=>{const f=await fixture(t),r=reports();await mkdir(f.output);await writeFile(join(f.output,'memory.json'),'keep');await assert.rejects(writePair(f.output,r.preflight,r.memory,integrity,e));assert.deepEqual(await readdir(f.output),['memory.json']);assert.equal(await readFile(join(f.output,'memory.json'),'utf8'),'keep');});
