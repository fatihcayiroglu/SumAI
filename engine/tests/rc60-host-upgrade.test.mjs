import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,readFile,rm,lstat,readdir,symlink} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import {upgradeHost,swapDirectories} from '../scripts/host-upgrade.mjs';
import {installHost} from '../scripts/host-install.mjs';
import {checkInstalledRelease} from '../scripts/host-layout.mjs';
import {verifyPackage} from '../scripts/integrity.mjs';
const source=fileURLToPath(new URL('../',import.meta.url));
async function fixture(fn){const root=await mkdtemp(join(tmpdir(),'sumai yükseltme '));try{
  const p=join(root,'project'),old=join(root,'old');await mkdir(p);await mkdir(old);
  const content='---\nname: sumai-agent\ndescription: Previous fixture\n---\nPrevious release\n';
  await writeFile(join(old,'SKILL.md'),content);await writeFile(join(old,'MANIFEST.sha256'),createHash('sha256').update(content).digest('hex')+'  SKILL.md\n');
  await fn(p,old,root);
}finally{await rm(root,{recursive:true,force:true});}}
const target=p=>join(p,'.agents','skills','sumai-agent');
for(const [host,dir] of [['codex','.agents'],['claude-code','.claude'],['cursor','.cursor']])test('upgrade and retain exact prior release: '+host,()=>fixture(async(p,old)=>{
  await installHost(host,p,{source:old,execute:true});const sibling=join(p,dir,'skills','other');await mkdir(sibling);await writeFile(join(sibling,'note'),'keep');
  const r=await upgradeHost(host,p,old,{execute:true});assert.equal(r.status,'upgraded_layout_verified');assert.equal(r.backupRetained,true);
  assert.equal((await verifyPackage(join(p,r.backupRelativeDirectory))).manifestSha256,(await verifyPackage(old)).manifestSha256);
  await checkInstalledRelease(host,p,source);assert.equal(await readFile(join(sibling,'note'),'utf8'),'keep');
}));
test('plan leaves project untouched',()=>fixture(async(p,old)=>{await installHost('codex',p,{source:old,execute:true});const before=await readdir(p);assert.equal((await upgradeHost('codex',p,old)).status,'planned_not_upgraded');assert.deepEqual(await readdir(p),before);await checkInstalledRelease('codex',p,old);}));
test('modified old install is preserved',()=>fixture(async(p,old)=>{await installHost('codex',p,{source:old,execute:true});await writeFile(join(target(p),'SKILL.md'),'edited');await assert.rejects(upgradeHost('codex',p,old,{execute:true}));assert.equal(await readFile(join(target(p),'SKILL.md'),'utf8'),'edited');}));
test('extra user file prevents upgrade',()=>fixture(async(p,old)=>{await installHost('codex',p,{source:old,execute:true});await writeFile(join(target(p),'notes'),'keep');await assert.rejects(upgradeHost('codex',p,old,{execute:true}));assert.equal(await readFile(join(target(p),'notes'),'utf8'),'keep');}));
test('corrupt replacement cannot touch prior installation',()=>fixture(async(p,old,root)=>{await installHost('codex',p,{source:old,execute:true});const next=join(root,'next');await mkdir(next);await assert.rejects(upgradeHost('codex',p,old,{source:next,execute:true}));await checkInstalledRelease('codex',p,old);}));
test('source cannot be current installation',()=>fixture(async(p,old)=>{await installHost('codex',p,{source:old,execute:true});await assert.rejects(upgradeHost('codex',p,target(p),{execute:true}));await checkInstalledRelease('codex',p,old);}));
test('linked destination is rejected',()=>fixture(async(p,old)=>{await mkdir(join(p,'.agents','skills'),{recursive:true});await symlink(old,target(p),process.platform==='win32'?'junction':'dir');await assert.rejects(upgradeHost('codex',p,old,{execute:true}));assert.ok((await lstat(target(p))).isSymbolicLink());await verifyPackage(old);}));
test('failed second rename restores old directory',()=>fixture(async(p)=>{const dest=join(p,'dest'),staged=join(p,'missing'),backup=join(p,'backup');await mkdir(dest);await writeFile(join(dest,'old'),'keep');assert.equal(await swapDirectories(dest,staged,backup,async()=>{}),'upgrade_rolled_back');assert.equal(await readFile(join(dest,'old'),'utf8'),'keep');}));
test('failed verification restores old and retains staged new',()=>fixture(async(p)=>{const dest=join(p,'dest'),staged=join(p,'staged'),backup=join(p,'backup');await mkdir(dest);await mkdir(staged);await writeFile(join(dest,'old'),'keep');await writeFile(join(staged,'new'),'keep new');assert.equal(await swapDirectories(dest,staged,backup,async()=>{throw Error('fault');}),'upgrade_rolled_back');assert.equal(await readFile(join(dest,'old'),'utf8'),'keep');assert.equal(await readFile(join(staged,'new'),'utf8'),'keep new');}));
test('CLI rejects non-explicit execution flags',()=>fixture(async(p,old)=>{const r=spawnSync(process.execPath,[join(source,'scripts','host-upgrade.mjs'),'codex',p,old,'--force'],{encoding:'utf8',timeout:15000});assert.ifError(r.error);assert.equal(r.status,1);assert.equal(JSON.parse(r.stdout).error,'host_upgrade_failed');assert.deepEqual(await readdir(p),[]);}));
test('rollback failure retains previous release for manual recovery',()=>fixture(async(p)=>{
  const dest=join(p,'dest'),staged=join(p,'staged'),backup=join(p,'backup');await mkdir(dest);await mkdir(staged);await writeFile(join(dest,'old'),'keep');await writeFile(join(staged,'new'),'keep new');
  const status=await swapDirectories(dest,staged,backup,async()=>{await mkdir(staged);await writeFile(join(staged,'block'),'block');throw Error('fault');});
  assert.equal(status,'upgrade_recovery_required');assert.equal(await readFile(join(backup,'old'),'utf8'),'keep');assert.equal(await readFile(join(dest,'new'),'utf8'),'keep new');
}));
