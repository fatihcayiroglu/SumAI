// RC87: exclusive publication. Every race here is reproduced deterministically by
// running a second writer inside the exact window between a check and a commit.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as realFs from 'node:fs/promises';
import {mkdtemp,mkdir,writeFile,readFile,rm,lstat,readdir,rename,link,rmdir} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {fileURLToPath} from 'node:url';
import {publishAtomicFile} from '../scripts/atomic-storage.mjs';
import {saveNew} from '../scripts/history.mjs';
import {publishDirectory,directoryPublication} from '../scripts/exclusive-publish.mjs';
import {installHost,recoverHostInstall} from '../scripts/host-install.mjs';
import {upgradeHost,recoverHostUpgrade} from '../scripts/host-upgrade.mjs';
import {checkInstalledRelease} from '../scripts/host-layout.mjs';
import {createUsageAccount} from '../scripts/usage-accounting.mjs';
import {createHash} from 'node:crypto';
import {writeFileSync} from 'node:fs';
const source=fileURLToPath(new URL('../',import.meta.url));
const posix=process.platform!=='win32';
const code=c=>Object.assign(new Error(c),{code:c});
async function absent(p){try{await lstat(p);return false;}catch(e){if(e.code==='ENOENT')return true;throw e;}}
async function dir(fn){const root=await mkdtemp(join(tmpdir(),'sumai özel yayın '));try{await fn(root);}finally{await rm(root,{recursive:true,force:true});}}
// A file system without hard links (FAT/exFAT) whose existence check is followed,
// before the rename, by another writer creating the destination.
const fatWithWriter=(dest,theirs)=>({...realFs,link:async()=>{throw code('EPERM');},
  lstat:async p=>{try{return await realFs.lstat(p);}catch(e){if(p===dest&&e.code==='ENOENT')await realFs.writeFile(dest,theirs);throw e;}}});

test('the checked-rename race is real and is reported as non-exclusive',()=>dir(async root=>{
  const dest=join(root,'state.json');
  const r=await publishAtomicFile(dest,'ours',{fs:fatWithWriter(dest,'theirs'),syncDirectory:false});
  // The other writer's file was replaced: the operating system offers no way to prevent it here.
  assert.equal(await readFile(dest,'utf8'),'ours');
  assert.equal(r.publication,'checked_rename');assert.equal(r.atomic,true);assert.equal(r.exclusive,false);assert.equal(r.exclusivity,'none');
}));
test('requireExclusive fails closed without touching the destination or leaving files',()=>dir(async root=>{
  const dest=join(root,'state.json');
  await assert.rejects(publishAtomicFile(dest,'ours',{fs:fatWithWriter(dest,'theirs'),requireExclusive:true,syncDirectory:false}),{code:'exclusive_publication_unsupported',linkError:'EPERM'});
  assert.equal(await absent(dest),true);assert.deepEqual(await readdir(root),[]);
  await writeFile(dest,'existing');
  await assert.rejects(publishAtomicFile(dest,'ours',{fs:fatWithWriter(dest,'theirs'),requireExclusive:true,syncDirectory:false}),{code:'exclusive_publication_unsupported'});
  assert.equal(await readFile(dest,'utf8'),'existing');assert.deepEqual(await readdir(root),['state.json']);
}));
test('hard-link publication is exclusive and reports its guarantees separately',()=>dir(async root=>{
  const dest=join(root,'state.json');
  const r=await publishAtomicFile(dest,'ours',{requireExclusive:true});
  assert.equal(r.publication,'hard_link');assert.equal(r.atomic,true);assert.equal(r.exclusivity,'guaranteed');
  assert.ok(['crash_durable','content_only'].includes(r.durability.guarantee));
  await assert.rejects(publishAtomicFile(dest,'again',{requireExclusive:true}),{code:'EEXIST'});
  assert.equal(await readFile(dest,'utf8'),'ours');assert.deepEqual(await readdir(root),['state.json']);
}));
test('history snapshots never overwrite where hard links are unavailable',()=>dir(async root=>{
  const dest=join(root,'run.json');
  await assert.rejects(saveNew(dest,{schemaVersion:1,runs:[]},{},{fs:fatWithWriter(dest,'theirs')}),{code:'exclusive_publication_unsupported'});
  assert.equal(await absent(dest),true);
  await writeFile(dest,'kept');
  await assert.rejects(saveNew(dest,{schemaVersion:1,runs:[]},{},{fs:fatWithWriter(dest,'theirs')}));
  assert.equal(await readFile(dest,'utf8'),'kept');
}));
// Operating-system assumptions the design rests on, verified on every CI platform.
test('platform primitives: file rename replaces, link and mkdir refuse',()=>dir(async root=>{
  await writeFile(join(root,'a'),'a');await writeFile(join(root,'b'),'b');
  await rename(join(root,'a'),join(root,'b'));assert.equal(await readFile(join(root,'b'),'utf8'),'a');
  await writeFile(join(root,'c'),'c');
  await assert.rejects(link(join(root,'c'),join(root,'b')),{code:'EEXIST'});
  await mkdir(join(root,'d'));await assert.rejects(mkdir(join(root,'d')),{code:'EEXIST'});
}));
test('platform primitives: directory rename never replaces a non-empty directory',()=>dir(async root=>{
  await mkdir(join(root,'from'));await writeFile(join(root,'from','x'),'x');
  await mkdir(join(root,'to'));await writeFile(join(root,'to','keep'),'keep');
  await assert.rejects(rename(join(root,'from'),join(root,'to')));
  assert.deepEqual(await readdir(join(root,'to')),['keep']);assert.deepEqual(await readdir(join(root,'from')),['x']);
}));
test('platform primitives: an empty directory target matches the declared mechanism',()=>dir(async root=>{
  await mkdir(join(root,'from'));await writeFile(join(root,'from','x'),'x');await mkdir(join(root,'to'));
  const d=directoryPublication(process.platform);
  if(d.mechanism==='rename_noreplace'){
    await assert.rejects(rename(join(root,'from'),join(root,'to')));assert.deepEqual(await readdir(join(root,'to')),[]);
    assert.equal(d.exclusivity,'guaranteed');
  }else{
    await rename(join(root,'from'),join(root,'to'));assert.deepEqual(await readdir(join(root,'to')),['x']);
    assert.equal(d.mechanism,'claim_then_rename');assert.equal(d.exclusivity,'claimed');
  }
}));
test('a directory created in the publication window is never replaced',()=>dir(async root=>{
  const from=join(root,'staged'),to=join(root,'slot');await mkdir(from);await writeFile(join(from,'ours'),'ours');
  let writer=null;
  const r=await publishDirectory(from,to,{ops:{rename:async(a,b)=>{
    try{await mkdir(b);await writeFile(join(b,'theirs'),'theirs');writer='created';}catch(e){writer=e.code;}
    return rename(a,b);}}}).then(v=>({ok:v}),e=>({err:e.code}));
  if(writer==='created'){assert.equal(r.err,'destination_exists');assert.deepEqual(await readdir(to),['theirs']);assert.deepEqual(await readdir(from),['ours']);}
  else{assert.equal(writer,'EEXIST');assert.equal(r.ok.atomic,true);assert.deepEqual(await readdir(to),['ours']);}
  assert.equal(posix?writer:'created',writer);
}));
test('a slot filled by foreign content during publication is refused and the content kept (POSIX: the claim is deleted first)',()=>dir(async root=>{
  const from=join(root,'staged'),to=join(root,'slot');await mkdir(from);await writeFile(join(from,'ours'),'ours');
  await assert.rejects(publishDirectory(from,to,{ops:{rename:async(a,b)=>{if(posix)await rmdir(b);await mkdir(b);await writeFile(join(b,'theirs'),'t');return rename(a,b);}}}));
  assert.deepEqual(await readdir(to),['theirs']);assert.deepEqual(await readdir(from),['ours']);
}));
test('a failed publication leaves the slot vacant (POSIX: the claim is released)',()=>dir(async root=>{
  const from=join(root,'staged'),to=join(root,'slot');await mkdir(from);
  await assert.rejects(publishDirectory(from,to,{ops:{rename:async()=>{throw code('EIO');}}}),{code:'EIO'});
  assert.equal(await absent(to),true);
  await mkdir(to);await assert.rejects(publishDirectory(from,to),{code:'destination_exists'});assert.deepEqual(await readdir(to),[]);
}));
async function oldRelease(root){
  const old=join(root,'old');await mkdir(old);
  const content='---\nname: sumai-agent\ndescription: Previous fixture\n---\nPrevious release\n';
  await writeFile(join(old,'SKILL.md'),content);await writeFile(join(old,'MANIFEST.sha256'),createHash('sha256').update(content).digest('hex')+'  SKILL.md\n');
  return old;
}
const slot=p=>join(p,'.agents','skills','sumai-agent');
test('install reports publication guarantees and recovery removes only an empty claim',()=>dir(async root=>{
  const p=join(root,'project');await mkdir(p);
  const r=await installHost('codex',p,{execute:true});
  assert.equal(r.publication,'atomic_rename');assert.equal(r.atomic,true);
  assert.deepEqual({m:r.publicationMechanism,e:r.exclusivity},{m:directoryPublication(process.platform).mechanism,e:directoryPublication(process.platform).exclusivity});
  // An unrelated empty skill folder with no publishing journal is never removed.
  const q=join(root,'other');await mkdir(slot(q),{recursive:true});
  const plan=await recoverHostInstall('codex',q,{execute:true});assert.deepEqual(plan.workspaces,[]);assert.deepEqual(await readdir(slot(q)),[]);
}));
test('upgrade recovery completes after a crash that left an empty claim in the active slot',()=>dir(async root=>{
  const p=join(root,'project');await mkdir(p);const old=await oldRelease(root);
  await installHost('codex',p,{source:old,execute:true});
  const up=await upgradeHost('codex',p,old,{execute:true});assert.equal(up.status,'upgraded_layout_verified');
  const staged=join(p,up.workspace,'.agents','skills','sumai-agent');
  await rename(slot(p),staged);await mkdir(slot(p));
  const plan=await recoverHostUpgrade('codex',p,up.workspace,old);
  assert.equal(plan.action,'complete_upgrade');assert.equal(plan.activeSlot,'empty_claim_directory');
  assert.equal((await recoverHostUpgrade('codex',p,up.workspace,old,{execute:true})).status,'upgrade_completed_after_recovery');
  await checkInstalledRelease('codex',p,source);
}));
test('a usage-lock holder that lost its lock fails closed instead of committing',()=>dir(async root=>{
  const path=join(root,'usage.json'),lock=path+'.lock';
  const foreign=JSON.stringify({pid:process.pid,createdAtMs:Date.now(),token:'f'.repeat(32)})+'\n';
  let calls=0,stealAt=0;
  // The second clock read happens inside the critical section, after the lock is ours:
  // another holder replaces the lock exactly there (as a misjudged stale-lock cleanup can).
  const now=()=>{if(++calls===stealAt)writeFileSync(lock,foreign);return Date.now();};
  const account=createUsageAccount({path,planId:'free',now,directorySync:async()=>({status:'synced'})});
  await account.reserve('task-0001');
  const before=await readFile(path,'utf8');
  stealAt=calls+2;
  await assert.rejects(account.reserve('task-0002'),{code:'usage_lock_lost'});
  assert.equal(await readFile(path,'utf8'),before);
  // The other holder's lock is never deleted by the holder that lost it.
  assert.equal(await readFile(lock,'utf8'),foreign);
  assert.ok((await readdir(root)).every(n=>!n.includes('.tmp-')));
}));
