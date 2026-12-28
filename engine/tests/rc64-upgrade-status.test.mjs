import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,rm,rename,symlink,readdir,lstat} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import {upgradeStatus} from '../scripts/host-upgrade-status.mjs';
import {hostPlan} from '../scripts/host-layout.mjs';
import {installHost} from '../scripts/host-install.mjs';
import {upgradeHost} from '../scripts/host-upgrade.mjs';
const source=fileURLToPath(new URL('../',import.meta.url));
const workspace='.sumai-upgrade-Ab12Cd';
async function release(dir,desc){await mkdir(dir,{recursive:true});const c='---\nname: sumai-agent\ndescription: '+desc+'\n---\n';await writeFile(join(dir,'SKILL.md'),c);await writeFile(join(dir,'MANIFEST.sha256'),createHash('sha256').update(c).digest('hex')+'  SKILL.md\n');}
async function fixture(fn,host='codex'){const root=await mkdtemp(join(tmpdir(),'sumai status '));try{
 const project=join(root,'project'),old=join(root,'old'),next=join(root,'next'),stage=join(project,workspace),parts=hostPlan(host).relativeDirectory.split('/'),active=join(project,...parts),staged=join(stage,...parts),backup=join(stage,'previous-release');
 await mkdir(stage,{recursive:true});await release(old,'Old');await release(next,'New');await installHost(host,project,{source:old,execute:true});await installHost(host,stage,{source:next,execute:true});
 await fn({root,project,old,next,stage,active,staged,backup,host});
 }finally{await rm(root,{recursive:true,force:true});}}
const status=f=>upgradeStatus(f.host,f.project,workspace,f.old,f.next);
for(const host of ['codex','claude-code','cursor'])test('classifies three upgrade stages on '+host,()=>fixture(async f=>{
 let r=await status(f);assert.deepEqual(r.slots,{active:'previous',backup:'absent',staged:'next'});assert.equal(r.observation,'previous_active_with_staged_next');
 await rename(f.active,f.backup);r=await status(f);assert.deepEqual(r.slots,{active:'absent',backup:'previous',staged:'next'});assert.equal(r.observation,'vacant_active_with_previous_backup');
 await rename(f.staged,f.active);r=await status(f);assert.deepEqual(r.slots,{active:'next',backup:'previous',staged:'absent'});assert.equal(r.observation,'new_active_with_previous_backup');
},host));
test('tampered backup and empty active are not reported as safe',()=>fixture(async f=>{
 await rename(f.active,f.backup);await writeFile(join(f.backup,'SKILL.md'),'corrupt');await mkdir(f.active);
 const r=await status(f);assert.deepEqual(r.slots,{active:'invalid_or_unreadable',backup:'invalid_or_unreadable',staged:'next'});assert.equal(r.observation,'manual_inspection_required');
}));
test('unrelated internally valid backup is distinct',()=>fixture(async f=>{await release(f.backup,'Other');assert.equal((await status(f)).slots.backup,'other_verified');}));
test('linked backup or active path is not followed',()=>fixture(async f=>{
 await rename(f.active,f.backup);await rm(f.backup,{recursive:true});await symlink(f.old,f.backup,process.platform==='win32'?'junction':'dir');await symlink(f.next,f.active,process.platform==='win32'?'junction':'dir');
 const r=await status(f);assert.equal(r.slots.active,'invalid_or_unreadable');assert.equal(r.slots.backup,'invalid_or_unreadable');
}));
test('linked workspace is refused',()=>fixture(async f=>{
 const moved=join(f.root,'moved');await rename(f.stage,moved);await symlink(moved,f.stage,process.platform==='win32'?'junction':'dir');await assert.rejects(status(f));
}));
test('sources cannot be active, staged or identical',()=>fixture(async f=>{
 for(const [a,b] of [[f.active,f.next],[f.old,f.staged],[f.old,f.old]])await assert.rejects(upgradeStatus(f.host,f.project,workspace,a,b));
}));
test('distinct sources with identical manifests are refused',()=>fixture(async f=>{
 await release(f.next,'Old');await assert.rejects(status(f));
}));
test('read-only CLI and invalid flags',()=>fixture(async f=>{
 const args=[join(source,'scripts','host-upgrade-status.mjs'),f.host,f.project,workspace,f.old,f.next];
 const before=await readdir(f.stage);const r=spawnSync(process.execPath,args,{encoding:'utf8',timeout:15000});
 assert.ifError(r.error);assert.equal(r.status,0);assert.equal(JSON.parse(r.stdout).slots.active,'previous');assert.deepEqual(await readdir(f.stage),before);await assert.rejects(lstat(f.backup),{code:'ENOENT'});
 const bad=spawnSync(process.execPath,[...args,'--execute'],{encoding:'utf8',timeout:15000});assert.equal(bad.status,1);assert.equal(JSON.parse(bad.stdout).error,'host_upgrade_status_failed');
}));
test('actual upgrade workspace is classified against retained sources',()=>fixture(async f=>{
 const r=await upgradeHost(f.host,f.project,f.old,{source:f.next,execute:true});assert.equal(r.status,'upgraded_layout_verified');
 const report=await upgradeStatus(f.host,f.project,r.workspace,f.old,f.next);assert.equal(report.observation,'new_active_with_previous_backup');
}));
