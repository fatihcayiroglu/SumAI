import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,readFile,rm,rename,symlink,lstat,readdir,cp} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import {restoreHost} from '../scripts/host-restore.mjs';
import {installHost} from '../scripts/host-install.mjs';
import {checkInstalledRelease,hostPlan} from '../scripts/host-layout.mjs';
import {verifyPackage} from '../scripts/integrity.mjs';
const source=fileURLToPath(new URL('../',import.meta.url));
const workspace='.sumai-upgrade-Ab12Cd';
async function release(dir,desc){await mkdir(dir,{recursive:true});const c=`---\nname: sumai-agent\ndescription: ${desc}\n---\n`;await writeFile(join(dir,'SKILL.md'),c);await writeFile(join(dir,'MANIFEST.sha256'),createHash('sha256').update(c).digest('hex')+'  SKILL.md\n');}
async function fixture(fn,host='codex'){const root=await mkdtemp(join(tmpdir(),'sumai kurtarma '));try{
  const project=join(root,'project'),prior=join(root,'previous'),stage=join(project,workspace),backup=join(stage,'previous-release'),dest=join(project,...hostPlan(host).relativeDirectory.split('/'));
  await mkdir(stage,{recursive:true});await release(prior,'Prior release');await installHost(host,project,{source:prior,execute:true});await rename(dest,backup);
  await fn({root,project,prior,stage,backup,dest,host});
}finally{await rm(root,{recursive:true,force:true});}}
const restore=(f,execute=true)=>restoreHost(f.host,f.project,workspace,f.prior,{execute});
for(const host of ['codex','claude-code','cursor'])test('restores exact previous release and preserves backup: '+host,()=>fixture(async f=>{
  const r=await restore(f);assert.equal(r.status,'restored_layout_verified');assert.equal(r.backupRetained,true);await checkInstalledRelease(host,f.project,f.prior);assert.deepEqual(await verifyPackage(f.backup),await verifyPackage(f.prior));
},host));
test('plan checks without creating active skill',()=>fixture(async f=>{const before=await readdir(f.stage);assert.equal((await restore(f,false)).status,'planned_not_restored');await assert.rejects(lstat(f.dest),{code:'ENOENT'});assert.deepEqual(await readdir(f.stage),before);}));
test('refuses active installation even if it matches prior',()=>fixture(async f=>{await installHost(f.host,f.project,{source:f.prior,execute:true});await assert.rejects(restore(f));await checkInstalledRelease(f.host,f.project,f.prior);await verifyPackage(f.backup);}));
test('refuses an empty active directory',()=>fixture(async f=>{await mkdir(f.dest);await assert.rejects(restore(f));assert.deepEqual(await readdir(f.dest),[]);await verifyPackage(f.backup);}));
test('refuses a modified backup without touching the active slot',()=>fixture(async f=>{await writeFile(join(f.backup,'SKILL.md'),'edited');await assert.rejects(restore(f));assert.equal(await readFile(join(f.backup,'SKILL.md'),'utf8'),'edited');await assert.rejects(lstat(f.dest),{code:'ENOENT'});}));
test('refuses a valid but different backup',()=>fixture(async f=>{await release(f.backup,'Different release');await verifyPackage(f.backup);await assert.rejects(restore(f));await assert.rejects(lstat(f.dest),{code:'ENOENT'});}));
test('refuses backup as independent trusted source',()=>fixture(async f=>{await assert.rejects(restoreHost(f.host,f.project,workspace,f.backup,{execute:true}));await verifyPackage(f.backup);}));
test('refuses workspace traversal',()=>fixture(async f=>{for(const name of ['../'+workspace,workspace+'/..',workspace+'\n','C:'+workspace])await assert.rejects(restoreHost(f.host,f.project,name,f.prior,{execute:true}));await assert.rejects(lstat(f.dest),{code:'ENOENT'});}));
test('refuses linked workspace',()=>fixture(async f=>{const outside=join(f.root,'outside');await rename(f.stage,outside);await symlink(outside,f.stage,process.platform==='win32'?'junction':'dir');await assert.rejects(restore(f));await verifyPackage(join(outside,'previous-release'));}));
test('refuses linked backup',()=>fixture(async f=>{await rm(f.backup,{recursive:true});await symlink(f.prior,f.backup,process.platform==='win32'?'junction':'dir');await assert.rejects(restore(f));await verifyPackage(f.prior);}));
test('refuses linked active skill',()=>fixture(async f=>{await symlink(f.prior,f.dest,process.platform==='win32'?'junction':'dir');await assert.rejects(restore(f));assert.ok((await lstat(f.dest)).isSymbolicLink());}));
test('retains staged new release and neighboring skills',()=>fixture(async f=>{const next=join(f.stage,'new-copy');await release(next,'New release');const sibling=join(f.dest,'..','neighbor');await mkdir(sibling);await writeFile(join(sibling,'user.txt'),'keep');await restore(f);await verifyPackage(next);assert.equal(await readFile(join(sibling,'user.txt'),'utf8'),'keep');}));
test('CLI refuses unrecognized execute flag',()=>fixture(async f=>{const r=spawnSync(process.execPath,[join(source,'scripts','host-restore.mjs'),f.host,f.project,workspace,f.prior,'--force'],{encoding:'utf8',timeout:15000});assert.ifError(r.error);assert.equal(r.status,1);assert.equal(JSON.parse(r.stdout).error,'host_restore_failed');await assert.rejects(lstat(f.dest),{code:'ENOENT'});}));
test('actual upgrade workspace can recover old release after active slot is vacated',()=>fixture(async f=>{
  const {upgradeHost}=await import('../scripts/host-upgrade.mjs');
  await rename(f.backup,f.dest);
  const u=await upgradeHost(f.host,f.project,f.prior,{source,execute:true});
  assert.equal(u.status,'upgraded_layout_verified');
  const held=join(f.root,'retained-new');await rename(f.dest,held);
  const r=await restoreHost(f.host,f.project,u.workspace,f.prior,{execute:true});
  assert.equal(r.status,'restored_layout_verified');await checkInstalledRelease(f.host,f.project,f.prior);
  assert.deepEqual(await verifyPackage(held),await verifyPackage(source));await verifyPackage(join(f.project,u.backupRelativeDirectory));
}));
