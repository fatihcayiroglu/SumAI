import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,rm,symlink} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import {installHost} from '../scripts/host-install.mjs';
import {checkInstalledRelease,checkLayout,hostPlan} from '../scripts/host-layout.mjs';
const source=fileURLToPath(new URL('../',import.meta.url));
async function fixture(host,fn){const root=await mkdtemp(join(tmpdir(),'sumai bağımsız '));try{
  const project=join(root,'project');await mkdir(project);await installHost(host,project,{source,execute:true});
  const dest=join(project,...hostPlan(host).relativeDirectory.split('/'));await fn({root,project,dest,host});
}finally{await rm(root,{recursive:true,force:true});}}
function cli(script,args){const r=spawnSync(process.execPath,[script,...args],{encoding:'utf8',timeout:15000});assert.ifError(r.error);return {status:r.status,body:JSON.parse(r.stdout)};}
for(const host of ['codex','claude-code','cursor'])test('installed CLI cannot attest itself: '+host,()=>fixture(host,({project,dest})=>{
  const r=cli(join(dest,'scripts','host-layout.mjs'),['--check',host,project]);assert.equal(r.status,1);assert.equal(r.body.error,'host_layout_invalid');
}));
test('installed smoke cannot attest itself',()=>fixture('codex',({project,dest})=>{
  const r=cli(join(dest,'scripts','host-smoke.mjs'),['codex',project]);assert.equal(r.status,1);assert.equal(r.body.error,'host_smoke_failed');
}));
test('programmatic comparison rejects identical physical directory',()=>fixture('codex',async({project,dest,host})=>{
  await assert.rejects(checkInstalledRelease(host,project,dest),{message:'host_layout_invalid'});
}));
test('ancestor alias does not bypass separate-source requirement',()=>fixture('codex',async({root,project,dest,host})=>{
  const alias=join(root,'alias');await symlink(project,alias,process.platform==='win32'?'junction':'dir');
  await assert.rejects(checkInstalledRelease(host,project,join(alias,...hostPlan(host).relativeDirectory.split('/'))),{message:'host_layout_invalid'});
}));
test('separate verified source still passes and layout-only self check remains available',()=>fixture('codex',async({project,host})=>{
  const result=await checkInstalledRelease(host,project,source);assert.equal(result.status,'layout_verified');assert.deepEqual(await checkLayout(host,project),result);
}));
