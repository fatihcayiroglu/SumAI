import test from 'node:test';
import assert from 'node:assert/strict';
import * as realFs from 'node:fs/promises';
import {mkdtemp,readFile,readdir,rm,utimes,writeFile} from 'node:fs/promises';
import {hostname,tmpdir} from 'node:os';
import {join} from 'node:path';
import {platform} from 'node:os';
import {publishAtomicFile,cleanupOrphans} from '../scripts/atomic-storage.mjs';

const uuid='11111111-1111-4111-8111-111111111111';
const day=24*60*60*1000;
const oldMs=Date.now()-2*day;
const oldDate=new Date(oldMs);
const fail=(code)=>Object.assign(new Error(code),{code});
async function inTemp(fn){const dir=await mkdtemp(join(tmpdir(),'sumai-atomic-storage-'));try{return await fn(dir);}finally{await rm(dir,{recursive:true,force:true});}}
async function seed(dir,{id=uuid,metadata,host=hostname(),purpose='history',tempContent='partial',ageMs=oldMs}={}){
  const base='.sumai-'+purpose+'-'+id;
  const tempPath=join(dir,base+'.tmp'),ownerPath=join(dir,base+'.owner');
  await writeFile(tempPath,tempContent);
  await utimes(tempPath,new Date(ageMs),new Date(ageMs));
  const record=metadata===undefined?{schemaVersion:1,purpose,tempFile:base+'.tmp',pid:999999,host,createdAtMs:ageMs,processStart:null,token:'0123456789abcdef0123456789abcdef'}:metadata;
  await writeFile(ownerPath,typeof record==='string'?record:JSON.stringify(record));
  await utimes(ownerPath,new Date(ageMs),new Date(ageMs));
  return {tempPath,ownerPath,base};
}
function fsWith(overrides){return Object.assign({},realFs,overrides);}

test('atomic publication reports separate durability and cleanup outcomes',()=>inTemp(async dir=>{
  const path=join(dir,'state.json');
  const result=await publishAtomicFile(path,'{ok:true}\n',{purpose:'history'});
  assert.equal(result.status,'published');
  assert.equal(result.published,true);
  assert.equal(result.durability.contentSynced,true);
  if(platform()==='win32'){
    assert.equal(result.durability.directorySynced,false);
    assert.ok(['EPERM','EISDIR','EINVAL','EACCES'].includes(result.durability.directorySyncError));
  }else assert.equal(result.durability.directorySynced,true);
  assert.equal(result.cleanup.temp.status,'removed');
  assert.equal(result.cleanup.owner.status,'removed');
  assert.equal(await readFile(path,'utf8'),'{ok:true}\n');
  assert.deepEqual(await readdir(dir),['state.json']);
}));

test('post-publication temp cleanup EPERM does not turn success into failure',()=>inTemp(async dir=>{
  const path=join(dir,'state.json');
  const denied=fsWith({unlink:async p=>{if(String(p).endsWith('.tmp'))throw fail('EPERM');return realFs.unlink(p);}});
  const result=await publishAtomicFile(path,'durable',{purpose:'history',fs:denied,hostname:'test-host',processStart:async()=>null,syncDirectory:false});
  assert.equal(result.status,'published');
  assert.equal(result.published,true);
  assert.equal(result.cleanup.temp.status,'failed');
  assert.equal(result.cleanup.temp.code,'EPERM');
  assert.equal(result.cleanup.owner.status,'retained');
  assert.equal(result.cleanup.owner.reason,'temp_cleanup_failed');
  assert.equal(await readFile(path,'utf8'),'durable');
  const names=await readdir(dir);
  assert.ok(names.includes('state.json'));
  assert.ok(names.some(n=>n.endsWith('.tmp')));
  assert.ok(names.some(n=>n.endsWith('.owner')));
  await assert.rejects(publishAtomicFile(path,'replacement',{purpose:'history'}),{code:'EEXIST'});
  assert.equal(await readFile(path,'utf8'),'durable');
}));

test('failure before publication removes temporary ownership and preserves destination',()=>inTemp(async dir=>{
  const path=join(dir,'state.json');
  const linkDenied=fsWith({link:async()=>{throw fail('EIO');}});
  await assert.rejects(publishAtomicFile(path,'new',{purpose:'history',fs:linkDenied,syncDirectory:false}),{code:'EIO'});
  assert.deepEqual(await readdir(dir),[]);
  await writeFile(path,'existing');
  await assert.rejects(publishAtomicFile(path,'new',{purpose:'history',syncDirectory:false}),{code:'EEXIST'});
  assert.equal(await readFile(path,'utf8'),'existing');
  assert.deepEqual(await readdir(dir),['state.json']);
}));

test('write failure before publication cleans up and does not create destination',()=>inTemp(async dir=>{
  const path=join(dir,'state.json');
  const writeDenied=fsWith({open:async(p,flags,mode)=>{
    const h=await realFs.open(p,flags,mode);
    if(String(p).endsWith('.tmp'))return {writeFile:async()=>{throw fail('ENOSPC');},sync:()=>h.sync(),close:()=>h.close()};
    return h;
  }});
  await assert.rejects(publishAtomicFile(path,'new',{purpose:'history',fs:writeDenied,syncDirectory:false}),{code:'ENOSPC'});
  assert.deepEqual(await readdir(dir),[]);
}));

test('directory durability failure is reported without failing publication',()=>inTemp(async dir=>{
  const path=join(dir,'state.json');
  const dirSyncDenied=fsWith({open:async(p,flags,mode)=>{
    if(flags==='r')return {sync:async()=>{throw fail('EPERM');},close:async()=>{}};
    return realFs.open(p,flags,mode);
  }});
  const result=await publishAtomicFile(path,'durable',{purpose:'history',fs:dirSyncDenied});
  assert.equal(result.status,'published');
  assert.equal(result.durability.directorySynced,false);
  assert.equal(result.durability.directorySyncError,'EPERM');
  assert.equal(await readFile(path,'utf8'),'durable');
}));

test('orphan cleanup never removes an active owner temp after 24 hours',()=>inTemp(async dir=>{
  const path=join(dir,'state.json');
  const denied=fsWith({unlink:async p=>{if(String(p).endsWith('.tmp'))throw fail('EPERM');return realFs.unlink(p);}});
  await publishAtomicFile(path,'published',{purpose:'history',fs:denied,syncDirectory:false});
  const before=await readdir(dir);
  const result=await cleanupOrphans(dir,{purpose:'history',minAgeMs:day,now:()=>Date.now()+3*day});
  assert.equal(result.status,'completed');
  assert.ok(result.skipped>=1);
  assert.ok(result.actions.some(a=>a.reason==='owner_active'||a.reason==='owner_active_without_identity'));
  assert.deepEqual((await readdir(dir)).sort(),before.sort());
}));

test('orphan cleanup skips missing, malformed, and foreign-host ownership metadata',()=>inTemp(async dir=>{
  const a=await seed(dir,{id:'22222222-2222-4222-8222-222222222222'});
  await rm(a.ownerPath);
  const b=await seed(dir,{id:'33333333-3333-4333-8333-333333333333',metadata:'{bad'});
  const meta=await seed(dir,{id:'44444444-4444-4444-8444-444444444444',host:'different-host'});
  await writeFile(join(dir,'ordinary.tmp'),'unrelated');
  const result=await cleanupOrphans(dir,{purpose:'history',minAgeMs:day,now:()=>Date.now(),isProcessAlive:async()=>false});
  assert.equal(result.removed,0);
  assert.ok(result.actions.some(a=>a.reason==='missing_owner_metadata'));
  assert.ok(result.actions.some(a=>a.reason==='invalid_metadata'));
  assert.ok(result.actions.some(a=>a.reason==='different_host'));
  assert.ok((await readdir(dir)).includes('ordinary.tmp'));
  assert.ok((await readdir(dir)).includes(a.base+'.tmp'));
  assert.ok((await readdir(dir)).includes(b.base+'.tmp'));
  assert.ok((await readdir(dir)).includes(meta.base+'.tmp'));
}));

test('orphan cleanup removes only definitively dead owners and handles PID reuse',()=>inTemp(async dir=>{
  const absent=await seed(dir,{id:'55555555-5555-4555-8555-555555555555'});
  const reused=await seed(dir,{id:'66666666-6666-4666-8666-666666666666',metadata:{schemaVersion:1,purpose:'history',tempFile:'.sumai-history-66666666-6666-4666-8666-666666666666.tmp',pid:999998,host:hostname(),createdAtMs:oldMs,processStart:'old-start',token:'0123456789abcdef0123456789abcdef'}});
  const result=await cleanupOrphans(dir,{purpose:'history',minAgeMs:day,now:()=>Date.now(),isProcessAlive:async pid=>pid===999998,processStart:async()=> 'new-start'});
  assert.equal(result.removed,2);
  assert.ok(result.actions.some(a=>a.file===absent.base+'.tmp'&&a.reason==='process_absent'));
  assert.ok(result.actions.some(a=>a.file===reused.base+'.tmp'&&a.reason==='pid_reused'));
  assert.deepEqual(await readdir(dir),[]);
}));

test('orphan cleanup treats unavailable process identity as active',()=>inTemp(async dir=>{
  const item=await seed(dir,{id:'77777777-7777-4777-8777-777777777777',metadata:{schemaVersion:1,purpose:'history',tempFile:'.sumai-history-77777777-7777-4777-8777-777777777777.tmp',pid:999997,host:hostname(),createdAtMs:oldMs,processStart:'known-start',token:'0123456789abcdef0123456789abcdef'}});
  const result=await cleanupOrphans(dir,{purpose:'history',minAgeMs:day,now:()=>Date.now(),isProcessAlive:async()=>true,processStart:async()=>null});
  assert.equal(result.removed,0);
  assert.ok(result.actions.some(a=>a.reason==='process_identity_unknown'));
  assert.ok((await readdir(dir)).includes(item.base+'.tmp'));
}));

test('orphan cleanup records permission errors and continues with other files',()=>inTemp(async dir=>{
  const a=await seed(dir,{id:'88888888-8888-4888-8888-888888888888'});
  const b=await seed(dir,{id:'99999999-9999-4999-8999-999999999999'});
  const denied=fsWith({unlink:async p=>{if(String(p).includes('88888888'))throw fail('EPERM');return realFs.unlink(p);}});
  const result=await cleanupOrphans(dir,{purpose:'history',minAgeMs:day,now:()=>Date.now(),fs:denied,isProcessAlive:async()=>false});
  assert.equal(result.status,'completed');
  assert.equal(result.failed,1);
  assert.equal(result.removed,1);
  assert.ok(result.actions.some(action=>action.file===a.base+'.tmp'&&action.code==='EPERM'));
  const names=await readdir(dir);
  assert.ok(names.includes(a.base+'.tmp'));
  assert.ok(!names.includes(b.base+'.tmp'));
}));

test('concurrent cleanup is idempotent and never throws on disappearing files',()=>inTemp(async dir=>{
  const ids=['aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa','bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb','cccccccc-cccc-4ccc-8ccc-cccccccccccc','dddddddd-dddd-4ddd-8ddd-dddddddddddd'];
  for(const id of ids)await seed(dir,{id});
  const options={purpose:'history',minAgeMs:day,now:()=>Date.now(),isProcessAlive:async()=>false};
  const [x,y]=await Promise.all([cleanupOrphans(dir,options),cleanupOrphans(dir,options)]);
  assert.equal(x.status,'completed');assert.equal(y.status,'completed');
  assert.equal(x.removed+y.removed,ids.length);
  assert.deepEqual(await readdir(dir),[]);
}));

test('cleanup rejects unsafe options and returns structured error for unreadable directory',()=>inTemp(async dir=>{
  await assert.rejects(cleanupOrphans(dir,{minAgeMs:-1}),/invalid_cleanup_age/);
  await assert.rejects(cleanupOrphans(dir,{maxEntries:0}),/invalid_cleanup_limit/);
  const denied=fsWith({opendir:async()=>{throw fail('EACCES');}});
  const result=await cleanupOrphans(dir,{fs:denied});
  assert.equal(result.status,'failed');
  assert.equal(result.error,'EACCES');
}));


test('owner metadata write failure removes the exclusively created owner file',()=>inTemp(async dir=>{
  const path=join(dir,'state.json');
  const ownerWriteDenied=fsWith({open:async(p,flags,mode)=>{
    const h=await realFs.open(p,flags,mode);
    if(String(p).endsWith('.owner'))return {writeFile:async()=>{throw fail('ENOSPC');},sync:()=>h.sync(),close:()=>h.close()};
    return h;
  }});
  const error=await publishAtomicFile(path,'new',{purpose:'history',fs:ownerWriteDenied,syncDirectory:false}).then(()=>assert.fail('published'),e=>e);
  assert.equal(error.code,'ENOSPC');
  assert.equal(error.cleanup.owner.status,'removed');
  assert.deepEqual(await readdir(dir),[]);
}));

test('truncated scan never strands a temp by removing only its owner record',()=>inTemp(async dir=>{
  await seed(dir);
  // Directory order is unspecified; present the owner before its temp and stop after one entry.
  const ownerFirst=fsWith({opendir:async p=>{const entries=(await realFs.readdir(p,{withFileTypes:true})).sort((a,b)=>Number(b.name.endsWith('.owner'))-Number(a.name.endsWith('.owner')));return {async *[Symbol.asyncIterator](){yield* entries;},close:async()=>{}};}});
  const first=await cleanupOrphans(dir,{purpose:'history',maxEntries:1,fs:ownerFirst,isProcessAlive:()=>false});
  assert.equal(first.truncated,true);
  assert.equal(first.removed,1);
  assert.deepEqual(await readdir(dir),[]);
}));
