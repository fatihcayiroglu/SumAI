import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,rm,rename,symlink,readFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {collectEvidence,reportByteLimit} from '../scripts/evidence-collect.mjs';
import {matrixPlatforms,matrixRuntimes} from '../scripts/evidence-matrix.mjs';
import {assessRetention,policy} from '../scripts/memory-gate.mjs';
import {release} from '../scripts/release-info.mjs';
import {verifyPackage} from '../scripts/integrity.mjs';
const mock={status:'integrity_ok',files:113,manifestSha256:'a'.repeat(64)};
const first=`${matrixPlatforms[0]}-${matrixRuntimes[0]}`,second=`${matrixPlatforms[0]}-${matrixRuntimes[1]}`;
const cli=fileURLToPath(new URL('../scripts/evidence-collect.mjs',import.meta.url));
const pkg=fileURLToPath(new URL('../',import.meta.url));
async function fixture(t,integrity=mock){
  const base=await mkdtemp(join(tmpdir(),'sumai rc50 '));t.after(()=>rm(base,{recursive:true,force:true}));
  const root=join(base,'raporlar');await mkdir(root);
  for(const platform of matrixPlatforms)for(const node of matrixRuntimes){
    const arch=platform==='darwin'?'arm64':'x64',folder=join(root,`${platform}-${node}`);await mkdir(folder);
    const samples=Array.from({length:11},(_,n)=>({round:n*100,heapUsed:10000000,arrayBuffers:100000,external:1000000,rss:100000000}));
    const preflight={status:'offline_preflight_pass',version:release.version,integrity,environment:{platform,arch,node},regression:{tests:release.testCount,pass:release.testCount,fail:0,cancelled:0,skipped:0,todo:0},localPlan:'planned_not_run',liveProviders:'not_run',agentHosts:'not_run',marketplace:'not_verified'};
    const memory={...assessRetention(samples),version:release.version,integrity,platform,arch,runtime:'v'+node,rounds:1000,calls:6000,peakConcurrent:2,responseCharacters:85000,policy:{...policy},samples};
    await writeFile(join(folder,'preflight.json'),JSON.stringify(preflight));await writeFile(join(folder,'memory.json'),JSON.stringify(memory));
  }
  return {base,root,folder:join(root,first),report:join(root,first,'preflight.json')};
}
async function edit(path,fn){const v=JSON.parse(await readFile(path,'utf8'));fn(v);await writeFile(path,JSON.stringify(v));}
test('collects all nine pairs and returns only the verified matrix summary',async t=>{
  const {root}=await fixture(t);const r=await collectEvidence(root,mock);
  assert.equal(r.status,'offline_matrix_consistency_pass');assert.equal(r.tests,release.testCount*9);assert.equal(r.calls,54000);assert.equal(r.environments.length,9);assert.equal(r.agentHosts,'not_run');assert.equal(r.liveProviders,'not_run');assert.equal(r.marketplace,'not_verified');
});
for(const [name,change] of [
 ['missing environment',async({folder})=>rm(folder,{recursive:true})],
 ['extra environment',async({root})=>mkdir(join(root,'extra'))],
 ['missing report',async({report})=>rm(report)],
 ['extra report',async({folder})=>writeFile(join(folder,'extra.json'),'{}')],
 ['swapped folders',async({root,base,folder})=>{const temp=join(base,'temp');await rename(folder,temp);await rename(join(root,second),folder);await rename(temp,join(root,second));}],
 ['stale package',async({report})=>edit(report,v=>v.integrity.manifestSha256='b'.repeat(64))],
 ['malformed JSON',async({report})=>writeFile(report,'{"a":')],
 ['duplicate JSON keys',async({report})=>{const text=await readFile(report,'utf8');await writeFile(report,text.replace(/^\{/,`{"status":"offline_preflight_pass",`));}],
 ['oversize report',async({report})=>writeFile(report,Buffer.alloc(reportByteLimit+1,32))],
 ['invalid UTF-8',async({report})=>writeFile(report,Buffer.from([0xff,0xfe,0xff]))],
 ['report is directory',async({report})=>{await rm(report);await mkdir(report);}],
 ['linked environment folder',async({base,folder})=>{const other=join(base,'other');await rename(folder,other);await symlink(other,folder,process.platform==='win32'?'junction':'dir');}]
])test('rejects '+name,async t=>{const f=await fixture(t);await change(f);await assert.rejects(collectEvidence(f.root,mock),/evidence_collection_failed/);});
test('CLI uses current package integrity and emits a safe failure for missing input',async t=>{
  const i=await verifyPackage(pkg);const {root}=await fixture(t,i);
  const ok=spawnSync(process.execPath,[cli,root],{encoding:'utf8',timeout:15000});assert.equal(ok.status,0,ok.stderr);assert.equal(JSON.parse(ok.stdout).manifestSha256,i.manifestSha256);
  const bad=spawnSync(process.execPath,[cli,join(root,'missing')],{encoding:'utf8',timeout:15000});assert.equal(bad.status,1);assert.deepEqual(JSON.parse(bad.stdout),{status:'error',error:'evidence_collection_failed'});
});
