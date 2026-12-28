import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,readFile,rm,lstat,readdir,rename} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {createHash} from 'node:crypto';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {spawnSync} from 'node:child_process';
import {installHost,recoverHostInstall} from '../scripts/host-install.mjs';
import {upgradeHost,recoverHostUpgrade} from '../scripts/host-upgrade.mjs';
import {checkInstalledRelease} from '../scripts/host-layout.mjs';
import {verifyPackage} from '../scripts/integrity.mjs';
const source=fileURLToPath(new URL('../',import.meta.url));
const installModule=pathToFileURL(join(source,'scripts','host-install.mjs')).href;
const target=p=>join(p,'.agents','skills','sumai-agent');
const fail=code=>Object.assign(new Error(code),{code});
async function absent(p){try{await lstat(p);return false;}catch(e){if(e.code==='ENOENT')return true;throw e;}}
const workspaces=async p=>(await readdir(p)).filter(n=>n.startsWith('.sumai-install-'));
async function fixture(fn){const root=await mkdtemp(join(tmpdir(),'sumai kurtarma '));try{
  const p=join(root,'project'),old=join(root,'old');await mkdir(p);await mkdir(old);
  const content='---\nname: sumai-agent\ndescription: Previous fixture\n---\nPrevious release\n';
  await writeFile(join(old,'SKILL.md'),content);await writeFile(join(old,'MANIFEST.sha256'),createHash('sha256').update(content).digest('hex')+'  SKILL.md\n');
  await fn(p,old,root);
}finally{await rm(root,{recursive:true,force:true});}}
// Run an install in a child process that dies (no cleanup, no finally) at a chosen step.
function crashInstall(project,step,count){
  const code=`import {installHost} from ${JSON.stringify(installModule)};let n=0;
const die=()=>process.exit(70);
const ops=${step==='copy'?`{syncFile:async p=>{if(++n===${count})die();const {open}=await import('node:fs/promises');const h=await open(p,'r+');await h.sync();await h.close();}}`:
step==='prepublish'?`{rename:async(a,b)=>{die();}}`:
`{syncDirectory:async d=>{if(d.endsWith('skills'))die();return {status:'synced'};}}`};
await installHost('codex',${JSON.stringify(project)},{execute:true,ops});`;
  return spawnSync(process.execPath,['--input-type=module','-e',code],{encoding:'utf8',timeout:30000,windowsHide:true});
}
test('install publishes atomically and reports durability',()=>fixture(async p=>{
  const r=await installHost('codex',p,{execute:true});
  assert.equal(r.status,'installed_layout_verified');assert.equal(r.publication,'atomic_rename');
  assert.ok(['crash_durable','content_only'].includes(r.durability.guarantee));
  if(process.platform!=='win32')assert.equal(r.durability.guarantee,'crash_durable');
  assert.deepEqual(await workspaces(p),[]);
}));
test('a copy fault leaves neither a skill folder nor a workspace',()=>fixture(async p=>{
  let n=0;
  await assert.rejects(installHost('codex',p,{execute:true,ops:{copyFile:async(a,b,f)=>{if(++n===20)throw fail('EIO');const {copyFile}=await import('node:fs/promises');return copyFile(a,b,f);}}}),{code:'EIO'});
  assert.equal(await absent(target(p)),true);assert.deepEqual(await workspaces(p),[]);
}));
test('a skill folder created by another writer during staging is never replaced',()=>fixture(async p=>{
  let n=0;
  const ops={syncFile:async()=>{if(++n===3)await mkdir(target(p),{recursive:true});}};
  await assert.rejects(installHost('codex',p,{execute:true,ops}));
  assert.deepEqual(await readdir(target(p)),[]);assert.deepEqual(await workspaces(p),[]);
}));
test('transient rename refusals are retried only while the slot stays vacant',()=>fixture(async p=>{
  let n=0;const {rename:real}=await import('node:fs/promises');
  const r=await installHost('codex',p,{execute:true,ops:{pause:async()=>{},rename:async(a,b)=>{if(++n<3)throw fail('EPERM');return real(a,b);}}});
  assert.equal(r.status,'installed_layout_verified');assert.equal(n,3);
  await rm(target(p),{recursive:true});n=0;
  await assert.rejects(installHost('codex',p,{execute:true,ops:{pause:async()=>{},rename:async()=>{n++;throw fail('EPERM');}}}),{code:'EPERM'});
  assert.equal(n,6);assert.equal(await absent(target(p)),true);assert.deepEqual(await workspaces(p),[]);
}));
test('crash while staging leaves the slot vacant and recovery discards the partial workspace',()=>fixture(async p=>{
  const r=crashInstall(p,'copy',10);assert.equal(r.status,70,r.stderr);
  assert.equal(await absent(target(p)),true);
  const ws=await workspaces(p);assert.equal(ws.length,1);
  const plan=await recoverHostInstall('codex',p);
  assert.deepEqual(plan.workspaces,[{workspace:ws[0],action:'planned_discard'}]);assert.equal(plan.slot,'vacant');
  const done=await recoverHostInstall('codex',p,{execute:true});
  assert.equal(done.workspaces[0].action,'discarded');assert.deepEqual(await workspaces(p),[]);assert.equal(await absent(target(p)),true);
  assert.equal((await installHost('codex',p,{execute:true})).status,'installed_layout_verified');
}));
test('crash after a complete verified staging rolls forward',()=>fixture(async p=>{
  const r=crashInstall(p,'prepublish');assert.equal(r.status,70,r.stderr);
  // RC87 design correction (owner-authorized exclusive publication): on POSIX the slot is
  // claimed with an empty directory before the rename, so a crash here leaves that claim.
  if(process.platform==='win32')assert.equal(await absent(target(p)),true);
  else assert.deepEqual(await readdir(target(p)),[]);
  const ws=await workspaces(p);assert.equal(ws.length,1);
  assert.equal((await recoverHostInstall('codex',p)).workspaces[0].action,'planned_roll_forward');
  const done=await recoverHostInstall('codex',p,{execute:true});
  assert.equal(done.workspaces[0].action,'rolled_forward');assert.equal(done.slot,'occupied');
  assert.equal((await checkInstalledRelease('codex',p,source)).integrity.manifestSha256,(await verifyPackage(source)).manifestSha256);
  assert.deepEqual(await workspaces(p),[]);
}));
test('crash after publication keeps the verified release and recovery only removes the journal workspace',()=>fixture(async p=>{
  const r=crashInstall(p,'postpublish');assert.equal(r.status,70,r.stderr);
  await checkInstalledRelease('codex',p,source);
  const done=await recoverHostInstall('codex',p,{execute:true});
  assert.deepEqual(done.workspaces.map(w=>w.action),['discarded']);
  await checkInstalledRelease('codex',p,source);assert.deepEqual(await workspaces(p),[]);
}));
test('recovery never deletes foreign content, another host or a different release',()=>fixture(async(p,old)=>{
  const r=crashInstall(p,'copy',10);assert.equal(r.status,70,r.stderr);
  const [ws]=await workspaces(p);
  await writeFile(join(p,ws,'notes.txt'),'mine');
  const plan=await recoverHostInstall('codex',p,{execute:true});
  assert.equal(plan.workspaces[0].action,'left_foreign_content');assert.equal(await readFile(join(p,ws,'notes.txt'),'utf8'),'mine');
  await rm(join(p,ws,'notes.txt'));
  assert.equal((await recoverHostInstall('cursor',p,{execute:true})).workspaces[0].action,'left_other_host');
  // A complete staged copy of a different release is discarded, never published.
  const other=crashInstall(p,'prepublish');assert.equal(other.status,70);
  const res=await recoverHostInstall('codex',p,{source:old,execute:true});
  assert.ok(res.workspaces.every(w=>w.action==='discarded'),JSON.stringify(res.workspaces));
  assert.equal(await absent(target(p)),true);
}));
test('concurrent installs into one project publish exactly one verified release',()=>fixture(async p=>{
  const results=await Promise.allSettled(Array.from({length:4},()=>installHost('codex',p,{execute:true})));
  assert.equal(results.filter(r=>r.status==='fulfilled').length,1,JSON.stringify(results.map(r=>r.status)));
  await checkInstalledRelease('codex',p,source);assert.deepEqual(await workspaces(p),[]);
}));
test('install CLI exposes recovery planning',()=>fixture(async p=>{
  const r=spawnSync(process.execPath,[join(source,'scripts','host-install.mjs'),'--recover','codex',p],{encoding:'utf8',windowsHide:true});
  assert.equal(r.status,0,r.stderr);const out=JSON.parse(r.stdout);
  assert.equal(out.status,'install_recovery_planned');assert.deepEqual(out.workspaces,[]);
  const bad=spawnSync(process.execPath,[join(source,'scripts','host-install.mjs'),'--recover','codex',p,'--force'],{encoding:'utf8',windowsHide:true});
  assert.equal(bad.status,1);
}));
test('an upgrade interrupted between its two renames is completed or rolled back by recovery',()=>fixture(async(p,old)=>{
  await installHost('codex',p,{source:old,execute:true});
  const up=await upgradeHost('codex',p,old,{execute:true});assert.equal(up.status,'upgraded_layout_verified');
  assert.ok(['crash_durable','content_only'].includes(up.durability.guarantee));
  const staged=join(p,up.workspace,'.agents','skills','sumai-agent');
  // State after a crash between "old -> backup" and "staged -> active".
  await rename(target(p),staged);
  const plan=await recoverHostUpgrade('codex',p,up.workspace,old);
  assert.equal(plan.action,'complete_upgrade');assert.equal(plan.status,'upgrade_recovery_planned');
  assert.equal((await recoverHostUpgrade('codex',p,up.workspace,old,{execute:true})).status,'upgrade_completed_after_recovery');
  await checkInstalledRelease('codex',p,source);
  // Without a staged copy, recovery restores the retained previous release by rename.
  await rm(target(p),{recursive:true});
  const back=await recoverHostUpgrade('codex',p,up.workspace,old,{execute:true});
  assert.equal(back.status,'upgrade_rolled_back_after_recovery');
  await checkInstalledRelease('codex',p,old);
  assert.equal((await recoverHostUpgrade('codex',p,up.workspace,old,{execute:true})).action,'none_active_slot_verified');
}));
