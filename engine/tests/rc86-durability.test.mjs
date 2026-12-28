import test from 'node:test';
import assert from 'node:assert/strict';
import * as realFs from 'node:fs/promises';
import {mkdtemp,readFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {publishAtomicFile,syncDirectoryDurability} from '../scripts/atomic-storage.mjs';
import {saveNew} from '../scripts/history.mjs';
import {createUsageAccount} from '../scripts/usage-accounting.mjs';
const fail=code=>Object.assign(new Error(code),{code});
async function inTemp(fn){const dir=await mkdtemp(join(tmpdir(),'sumai-durability-'));try{return await fn(dir);}finally{await rm(dir,{recursive:true,force:true});}}
const dirFs=(syncImpl,openImpl)=>Object.assign({},realFs,{open:async(p,flags,mode)=>{if(flags==='r'){if(openImpl)return openImpl(p);return {sync:syncImpl,close:async()=>{}};}return realFs.open(p,flags,mode);}});
const t0=Date.UTC(2026,0,10);
test('directory flush outcome is classified per platform and never overstated',async()=>{
  const cases=[
    ['linux','EIO','failed'],['linux','EINVAL','unsupported'],['darwin','ENOTSUP','unsupported'],['darwin','EACCES','failed'],
    ['win32','EISDIR','unsupported'],['win32','EPERM','unsupported'],['win32','EIO','failed']];
  for(const [platform,code,status] of cases){
    const r=await syncDirectoryDurability('/x',{platform,fs:dirFs(async()=>{throw fail(code);})});
    assert.deepEqual(r,{status,code},platform+' '+code);
  }
  const openFails=await syncDirectoryDurability('/x',{platform:'win32',fs:dirFs(null,async()=>{throw fail('EISDIR');})});
  assert.equal(openFails.status,'unsupported');
  let calls=0;
  const retried=await syncDirectoryDurability('/x',{platform:'linux',fs:dirFs(async()=>{if(++calls===1)throw fail('EINTR');})});
  assert.deepEqual(retried,{status:'synced'});assert.equal(calls,2);
  await assert.rejects(syncDirectoryDurability(''),{code:'invalid_directory'});
});
test('a real directory flush on this platform is truthful',()=>inTemp(async dir=>{
  const r=await syncDirectoryDurability(dir);
  if(process.platform==='win32')assert.ok(['synced','unsupported'].includes(r.status),JSON.stringify(r));
  else assert.deepEqual(r,{status:'synced'});
}));
test('publication reports an explicit guarantee level',()=>inTemp(async dir=>{
  const ok=await publishAtomicFile(join(dir,'a.json'),'a',{purpose:'history',platform:'linux',fs:dirFs(async()=>{})});
  assert.equal(ok.durability.directory,'synced');assert.equal(ok.durability.guarantee,'crash_durable');assert.equal(ok.durability.directorySynced,true);
  const failed=await publishAtomicFile(join(dir,'b.json'),'b',{purpose:'history',platform:'linux',fs:dirFs(async()=>{throw fail('EIO');})});
  assert.equal(failed.status,'published');
  assert.equal(failed.durability.directory,'failed');assert.equal(failed.durability.guarantee,'content_only');assert.equal(failed.durability.directorySyncError,'EIO');
  const unsupported=await publishAtomicFile(join(dir,'c.json'),'c',{purpose:'history',platform:'win32',fs:dirFs(async()=>{throw fail('EISDIR');})});
  assert.equal(unsupported.durability.directory,'unsupported');assert.equal(unsupported.durability.guarantee,'content_only');assert.equal(unsupported.durability.directorySynced,false);
  const skipped=await publishAtomicFile(join(dir,'d.json'),'d',{purpose:'history',syncDirectory:false});
  assert.equal(skipped.durability.directory,'not_requested');assert.equal(skipped.durability.directorySynced,null);
}));
test('history snapshots now request the directory flush',()=>inTemp(async dir=>{
  const r=await saveNew(join(dir,'state.json'),{schemaVersion:1,runs:[]},{});
  assert.notEqual(r.durability.directory,'not_requested');
  if(process.platform!=='win32')assert.equal(r.durability.guarantee,'crash_durable');
}));
test('usage accounting flushes the state directory after each commit point',()=>inTemp(async dir=>{
  const seen=[];
  const acct=createUsageAccount({path:join(dir,'usage','state.json'),planId:'free',now:()=>t0,directorySync:async d=>{seen.push(d);return {status:'synced'};}});
  const r=await acct.reserve('task-1');assert.equal(r.durability.guarantee,'crash_durable');
  const c=await acct.commit('task-1');assert.equal(c.durability.directory,'synced');
  await acct.reserve('task-2');assert.equal((await acct.release('task-2')).durability.directory,'synced');
  assert.equal((await acct.recover()).durability.directory,'synced');
  assert.deepEqual(seen,Array(5).fill(join(dir,'usage')));
  const real=createUsageAccount({path:join(dir,'real.json'),planId:'free',now:()=>t0});
  const rr=await real.reserve('task-3');
  if(process.platform!=='win32')assert.equal(rr.durability.guarantee,'crash_durable');
}));
test('a failed usage flush fails closed and keeps on-disk accounting conservative',()=>inTemp(async dir=>{
  const path=join(dir,'state.json');let mode='failed';
  const acct=createUsageAccount({path,planId:'free',now:()=>t0,directorySync:async()=>mode==='throw'?(()=>{throw fail('EIO');})():mode==='bogus'?{status:'maybe'}:{status:mode,code:'EIO'}});
  await assert.rejects(acct.reserve('task-1'),e=>e.code==='usage_durability_failed'&&e.directorySyncError==='EIO');
  const disk=JSON.parse(await readFile(path,'utf8'));
  assert.equal(disk.reservations.length,1,'the written reservation still holds quota until its lease ends');
  mode='unsupported';
  const again=await acct.reserve('task-1');
  assert.equal(again.status,'already_reserved');
  const committed=await acct.commit('task-1');assert.equal(committed.durability.guarantee,'content_only');
  for(mode of ['throw','bogus']){await acct.reserve('task-'+mode).then(()=>assert.fail('accepted'),e=>assert.equal(e.code,'usage_durability_failed'));}
  assert.throws(()=>createUsageAccount({path,planId:'free',directorySync:'no'}),{code:'invalid_usage_options'});
}));
test('without hard links, publication falls back to a checked rename and says it is not exclusive',()=>inTemp(async dir=>{
  const noLink=code=>Object.assign({},realFs,{link:async()=>{throw fail(code);}});
  for(const code of ['EPERM','ENOTSUP','EOPNOTSUPP','ENOSYS']){
    const path=join(dir,code+'.json');
    const r=await publishAtomicFile(path,'{"ok":true}\n',{fs:noLink(code)});
    assert.equal(r.publication,'checked_rename');assert.equal(r.exclusive,false);
    assert.equal(await readFile(path,'utf8'),'{"ok":true}\n');
    assert.deepEqual((await realFs.readdir(dir)).filter(n=>!n.endsWith('.json')),[],'no temp or owner files left');
  }
  // An existing destination is never replaced by the fallback.
  const path=join(dir,'EPERM.json');
  await assert.rejects(publishAtomicFile(path,'new\n',{fs:noLink('EPERM')}),{code:'EEXIST'});
  assert.equal(await readFile(path,'utf8'),'{"ok":true}\n');
  // Other link failures, or an explicit opt-out, still fail closed.
  await assert.rejects(publishAtomicFile(join(dir,'io.json'),'x',{fs:noLink('EIO')}),{code:'EIO'});
  await assert.rejects(publishAtomicFile(join(dir,'off.json'),'x',{fs:noLink('EPERM'),linkFallback:false}),{code:'EPERM'});
  assert.deepEqual((await realFs.readdir(dir)).sort(),['ENOSYS.json','ENOTSUP.json','EOPNOTSUPP.json','EPERM.json']);
  const normal=await publishAtomicFile(join(dir,'linked.json'),'x');
  assert.equal(normal.publication,'hard_link');assert.equal(normal.exclusive,true);
}));
