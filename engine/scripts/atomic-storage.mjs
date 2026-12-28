// Owner-attested atomic file publication and conservative orphan cleanup.
// Publication success is independent from best-effort temporary cleanup.
import {randomBytes,randomUUID} from 'node:crypto';
import {constants} from 'node:fs';
import * as defaultFs from 'node:fs/promises';
import {hostname as systemHostname} from 'node:os';
import {basename,dirname,join} from 'node:path';
import {parseStrictJson} from './strict-json.mjs';

const DEFAULT_MIN_AGE_MS=24*60*60*1000;
const MAX_OWNER_BYTES=4096;
const PURPOSE=/^[a-z0-9][a-z0-9-]{0,31}$/;
const TOKEN=/^[0-9a-f]{32}$/;
const UUID_LIKE=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const errorCode=e=>{try{const d=e==null?null:Object.getOwnPropertyDescriptor(e,'code');return d&&Object.hasOwn(d,'value')&&typeof d.value==='string'?d.value:'unknown_error';}catch{return 'unknown_error';}};
const fail=code=>Object.assign(new Error(code),{code});
const isFileStat=st=>Boolean(st&&st.isFile&&st.isFile()&&!(st.isSymbolicLink&&st.isSymbolicLink()));

export function isProcessAlive(pid){
  if(!Number.isSafeInteger(pid)||pid<=0)return 'unknown';
  if(pid===process.pid)return true;
  try{process.kill(pid,0);return true;}
  catch(e){const code=errorCode(e);if(code==='ESRCH')return false;return 'unknown';}
}
async function readSmallText(path){
  try{return await defaultFs.readFile(path,'utf8');}catch{return null;}
}
export async function processStartIdentity(pid){
  if(!Number.isSafeInteger(pid)||pid<=0||process.platform!=='linux')return null;
  const stat=await readSmallText('/proc/'+pid+'/stat');
  if(!stat)return null;
  const close=stat.lastIndexOf(')');if(close<0)return null;
  const fields=stat.slice(close+2).trim().split(/\s+/);
  const start=fields[19]; // Linux /proc/[pid]/stat field 22 (1-based after comm).
  if(!/^\d+$/.test(start||''))return null;
  const boot=await readSmallText('/proc/sys/kernel/random/boot_id');
  return (boot?boot.trim()+':':'')+start;
}

function names(purpose,id){
  const base='.sumai-'+purpose+'-'+id;
  return {temp:base+'.tmp',owner:base+'.owner'};
}
function validateDirectory(directory){
  if(typeof directory!=='string'||!directory||directory.includes('\0'))throw fail('invalid_storage_directory');
}
function validatePurpose(purpose){
  if(typeof purpose!=='string'||!PURPOSE.test(purpose))throw fail('invalid_storage_purpose');
}
function validateId(id){
  if(typeof id!=='string'||!UUID_LIKE.test(id))return false;
  return true;
}
async function settleUnlink(path,fs){
  try{await fs.unlink(path);return {status:'removed'};}
  catch(e){const code=errorCode(e);return code==='ENOENT'?{status:'missing'}:{status:'failed',code};}
}
async function claimUnlink(path,fs){
  const claim=path+'.claim-'+randomBytes(6).toString('hex');
  try{await fs.rename(path,claim);}
  catch(e){const code=errorCode(e);return code==='ENOENT'?{status:'missing'}:{status:'failed',code};}
  try{await fs.unlink(claim);return {status:'removed'};}
  catch(e){const code=errorCode(e);try{await fs.rename(claim,path);}catch{}return {status:'failed',code};}
}
async function cleanupPair(tempPath,ownerPath,fs,{keepOwnerOnTempFailure=true}={}){
  const temp=await settleUnlink(tempPath,fs);
  if(temp.status==='failed'&&keepOwnerOnTempFailure)return {temp,owner:{status:'retained',reason:'temp_cleanup_failed'}};
  const owner=await settleUnlink(ownerPath,fs);
  return {temp,owner};
}
// Directory durability is platform dependent. POSIX file systems need an fsync
// of the containing directory before a create/link/rename survives a crash.
// Windows (and some POSIX file systems) do not allow a directory handle to be
// flushed from Node.js; that is reported as unsupported, never as synced.
const DIRECTORY_SYNC_UNSUPPORTED={win32:new Set(['EPERM','EISDIR','EINVAL','EACCES','ENOTSUP','EOPNOTSUPP']),posix:new Set(['EINVAL','ENOTSUP','EOPNOTSUPP'])};
const DIRECTORY_SYNC_TRANSIENT=new Set(['EINTR','EAGAIN']);
const LINK_UNSUPPORTED=new Set(['EPERM','ENOTSUP','EOPNOTSUPP','ENOSYS']);
export async function syncDirectoryDurability(directory,{fs=defaultFs,platform=process.platform}={}){
  if(typeof directory!=='string'||!directory)throw fail('invalid_directory');
  const unsupported=platform==='win32'?DIRECTORY_SYNC_UNSUPPORTED.win32:DIRECTORY_SYNC_UNSUPPORTED.posix;
  let code=null;
  for(let attempt=0;attempt<2;attempt++){
    let handle=null;
    try{
      handle=await fs.open(directory,'r');
      await handle.sync();
      return {status:'synced'};
    }catch(e){code=errorCode(e);if(!DIRECTORY_SYNC_TRANSIENT.has(code))break;}
    finally{if(handle){try{await handle.close();}catch{/* Directory close is best effort. */}}}
  }
  return {status:unsupported.has(code)?'unsupported':'failed',code};
}
function durabilityReport(directory){
  // Backward-compatible fields plus an explicit guarantee level.
  if(directory===null)return {contentSynced:true,directorySynced:null,directory:'not_requested',guarantee:'content_only'};
  const report={contentSynced:true,directorySynced:directory.status==='synced',directory:directory.status,guarantee:directory.status==='synced'?'crash_durable':'content_only'};
  if(directory.code)report.directorySyncError=directory.code;
  return report;
}
async function writeOwner(ownerPath,metadata,fs,created){
  const handle=await fs.open(ownerPath,'wx',0o600);
  // Exclusively created here: a failed write must still be cleaned up as ours.
  created();
  try{
    await handle.writeFile(JSON.stringify(metadata)+'\n','utf8');
    await handle.sync();
  }finally{try{await handle.close();}catch{}}
}

export async function publishAtomicFile(path,data,options={}){
  if(typeof path!=='string'||!path||path.includes('\0'))throw fail('invalid_storage_path');
  const fs=options.fs??defaultFs;
  const purpose=options.purpose??'atomic';
  validatePurpose(purpose);
  const now=options.now??Date.now;
  const host=options.hostname??systemHostname();
  const pid=options.pid??process.pid;
  const getStart=options.processStart??processStartIdentity;
  const makeId=options.randomUUID??randomUUID;
  let id;try{id=String(makeId());}catch{throw fail('invalid_storage_id');}
  if(!validateId(id))throw fail('invalid_storage_id');
  const {temp,owner}=names(purpose,id);
  const directory=dirname(path),tempPath=join(directory,temp),ownerPath=join(directory,owner);
  // Create and durably record ownership before the temporary file exists.
  let processStart=null;try{const value=await getStart(pid);processStart=typeof value==='string'&&value.length<=256?value:null;}catch{processStart=null;}
  let token;try{token=options.token??randomBytes(16).toString('hex');}catch{throw fail('invalid_storage_token');}
  if(typeof token!=='string'||!TOKEN.test(token))throw fail('invalid_storage_token');
  const metadata={schemaVersion:1,purpose,tempFile:temp,pid,host,createdAtMs:now(),processStart,token};
  let ownerCreated=false,tempCreated=false,published=false,publication=null;
  try{
    await writeOwner(ownerPath,metadata,fs,()=>{ownerCreated=true;});
    const handle=await fs.open(tempPath,'wx',options.mode??0o600);tempCreated=true;
    try{
      try{await handle.writeFile(data,typeof data==='string'?'utf8':undefined);await handle.sync();}
      finally{try{await handle.close();}catch{}}
    }catch(e){throw e;}
    // Hard links give an atomic, no-clobber publication. File systems without
    // hard links (FAT/exFAT and some network shares) fall back to a checked
    // rename: still atomic for readers and crash-safe, but exclusivity against a
    // concurrent writer of the same path is NOT guaranteed (a file created between
    // the check and the rename is replaced); it is reported as exclusivity 'none'.
    try{await fs.link(tempPath,path);publication='hard_link';}
    catch(e){
      if(!LINK_UNSUPPORTED.has(errorCode(e))||options.linkFallback===false)throw e;
      // RC87: no platform API reachable from Node.js offers an atomic no-replace
      // rename for files (Windows replaces, POSIX replaces), so a caller that
      // requires exclusive publication fails closed here instead of racing.
      if(options.requireExclusive===true)throw Object.assign(new Error('exclusive_publication_unsupported'),{code:'exclusive_publication_unsupported',linkError:errorCode(e)});
      let exists=true;try{await fs.lstat(path);}catch(error){if(errorCode(error)!=='ENOENT')throw error;exists=false;}
      if(exists)throw Object.assign(new Error('EEXIST: destination exists'),{code:'EEXIST'});
      await fs.rename(tempPath,path);publication='checked_rename';
    }
    published=true;
  }catch(e){
    let cleanup=null;
    if(tempCreated||ownerCreated)cleanup=await cleanupPair(tempPath,ownerPath,fs,{keepOwnerOnTempFailure:true});
    if(cleanup){try{e.cleanup=cleanup;}catch{}}
    throw e;
  }
  // The destination is published. Durability and cleanup are reported separately
  // and must never turn a successful publication into a retryable failure.
  const durability=durabilityReport(options.syncDirectory===false?null:await syncDirectoryDurability(directory,{fs,platform:options.platform??process.platform}));
  const cleanup=await cleanupPair(tempPath,ownerPath,fs,{keepOwnerOnTempFailure:true});
  const result={status:'published',path,published:true,publication,atomic:true,exclusive:publication==='hard_link',exclusivity:publication==='hard_link'?'guaranteed':'none',bytes:typeof data==='string'?Buffer.byteLength(data,'utf8'):data?.byteLength??null,durability,cleanup};
  if(cleanup.temp.status==='failed')result.warnings=[{stage:'temp_cleanup',code:cleanup.temp.code}];
  if(cleanup.owner.status==='failed'){(result.warnings??=[]).push({stage:'owner_cleanup',code:cleanup.owner.code});}
  return result;
}

function validMetadata(metadata,expected,purpose,host){
  if(!metadata||typeof metadata!=='object'||Array.isArray(metadata))return 'invalid_metadata';
  const keys=['schemaVersion','purpose','tempFile','pid','host','createdAtMs','processStart','token'];
  if(Reflect.ownKeys(metadata).some(k=>typeof k!=='string'||!keys.includes(k)))return 'invalid_metadata';
  if(metadata.schemaVersion!==1||metadata.purpose!==purpose||metadata.tempFile!==expected)return 'invalid_metadata';
  if(!Number.isSafeInteger(metadata.pid)||metadata.pid<=0||typeof metadata.host!=='string'||!metadata.host||metadata.host.length>255)return 'invalid_metadata';
  if(!Number.isSafeInteger(metadata.createdAtMs)||metadata.createdAtMs<0)return 'invalid_metadata';
  if(metadata.processStart!==null&&(typeof metadata.processStart!=='string'||metadata.processStart.length>256))return 'invalid_metadata';
  if(typeof metadata.token!=='string'||!TOKEN.test(metadata.token))return 'invalid_metadata';
  if(metadata.host!==host)return 'different_host';
  return null;
}
async function readOwner(ownerPath,fs){
  const flags=constants.O_RDONLY|(constants.O_NOFOLLOW??0);
  let handle;
  try{handle=await fs.open(ownerPath,flags);}
  catch(e){const code=errorCode(e);return {status:code==='ENOENT'?'missing':'failed',code};}
  try{
    const st=await handle.stat();
    if(!isFileStat(st)||st.size>MAX_OWNER_BYTES)return {status:'unsafe',reason:'invalid_owner_file'};
    const bytes=await handle.readFile();
    if(bytes.length>MAX_OWNER_BYTES)return {status:'unsafe',reason:'invalid_owner_file'};
    let metadata;
    try{metadata=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(bytes));}
    catch{return {status:'unsafe',reason:'invalid_metadata'};}
    return {status:'ok',metadata};
  }catch(e){return {status:'failed',code:errorCode(e)};}
  finally{try{await handle.close();}catch{}}
}
async function ownership(metadata,options){
  const alive=options.isProcessAlive??isProcessAlive;
  let state;
  try{state=await alive(metadata.pid);}catch{state='unknown';}
  if(state===false)return {dead:true,reason:'process_absent'};
  if(state!==true)return {dead:false,reason:'process_state_unknown'};
  if(metadata.processStart){
    const getStart=options.processStart??processStartIdentity;
    let current=null;try{current=await getStart(metadata.pid);}catch{current=null;}
    if(typeof current==='string'&&current!==metadata.processStart)return {dead:true,reason:'pid_reused'};
    if(typeof current!=='string')return {dead:false,reason:'process_identity_unknown'};
    return {dead:false,reason:'owner_active'};
  }
  return {dead:false,reason:'owner_active_without_identity'};
}

async function acquireCleanLock(tempPath,fs,current,minAgeMs){
  const lockPath=tempPath+'.clean.lock';
  let lastCode='unknown_error';
  for(let attempt=0;attempt<5;attempt++){
    try{const handle=await fs.open(lockPath,'wx');await handle.close();return {status:'locked',lockPath};}
    catch(e){
      const code=errorCode(e);lastCode=code;
      if(code==='EEXIST'){
        if(attempt===0){
          try{const st=await fs.lstat(lockPath);if(current-st.mtimeMs>=minAgeMs){await claimUnlink(lockPath,fs);continue;}}catch{}
        }
        return {status:'busy'};
      }
      if(code==='EPERM'||code==='EBUSY'||code==='EACCES'){
        if(attempt<4){await new Promise(resolve=>setTimeout(resolve,5));continue;}
      }
      return {status:'failed',code};
    }
  }
  return {status:'failed',code:lastCode};
}export async function cleanupOrphans(directory,options={}){
  validateDirectory(directory);
  const fs=options.fs??defaultFs;
  const purpose=options.purpose;
  if(purpose!==undefined)validatePurpose(purpose);
  const minAgeMs=options.minAgeMs??DEFAULT_MIN_AGE_MS;
  const maxEntries=options.maxEntries??500;
  if(!Number.isSafeInteger(minAgeMs)||minAgeMs<0||minAgeMs>30*24*60*60*1000)throw fail('invalid_cleanup_age');
  if(!Number.isSafeInteger(maxEntries)||maxEntries<1||maxEntries>10000)throw fail('invalid_cleanup_limit');
  const now=options.now??Date.now;
  const host=options.hostname??systemHostname();
  const summary={status:'completed',directory,scanned:0,candidates:0,removed:0,skipped:0,failed:0,truncated:false,actions:[]};
  let dirHandle;
  try{dirHandle=await fs.opendir(directory);}
  catch(e){const code=errorCode(e);return {...summary,status:code==='ENOENT'?'missing':'failed',error:code};}
  const ownerEntries=new Set(),tempEntries=[];const regex=/^\.sumai-([a-z0-9][a-z0-9-]{0,31})-([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\.(tmp|owner)$/i;
  try{
    for await(const entry of dirHandle){
      if(++summary.scanned>maxEntries){summary.truncated=true;break;}
      if(!entry.isFile())continue;
      const m=regex.exec(entry.name);if(!m)continue;
      const matchPurpose=m[1],id=m[2],kind=m[3];
      if(purpose!==undefined&&matchPurpose!==purpose)continue;
      if(kind==='owner')ownerEntries.add(matchPurpose+'/'+id);
      else tempEntries.push({purpose:matchPurpose,id,name:entry.name});
    }
  }catch(e){summary.status='failed';summary.error=errorCode(e);return summary;}
  finally{try{await dirHandle.close();}catch{}}
  const seenOwners=new Set();
  const processCandidate=async({purpose:matchPurpose,id,name,ownerOnly=false})=>{
    summary.candidates++;
    const expected=names(matchPurpose,id),tempPath=join(directory,expected.temp),ownerPath=join(directory,expected.owner);
    if(!ownerOnly)seenOwners.add(matchPurpose+'/'+id);
    const ownerRead=await readOwner(ownerPath,fs);
    if(ownerRead.status==='missing'){summary.skipped++;summary.actions.push({file:name,status:'skipped',reason:'missing_owner_metadata'});return;}
    if(ownerRead.status!=='ok'){summary.skipped++;summary.actions.push({file:name,status:'skipped',reason:ownerRead.reason??'owner_unreadable'});return;}
    const invalid=validMetadata(ownerRead.metadata,expected.temp,matchPurpose,host);
    if(invalid){summary.skipped++;summary.actions.push({file:name,status:'skipped',reason:invalid});return;}
    const current=now();
    if(!Number.isSafeInteger(current)||current-ownerRead.metadata.createdAtMs<minAgeMs){summary.skipped++;summary.actions.push({file:name,status:'skipped',reason:'too_young'});return;}
    let tempStat=null;
    try{tempStat=await fs.lstat(tempPath);}
    catch(e){const code=errorCode(e);if(code!=='ENOENT'){summary.failed++;summary.actions.push({file:name,status:'failed',reason:'temp_stat_failed',code});return;}}
    if(tempStat){
      if(!isFileStat(tempStat)){summary.skipped++;summary.actions.push({file:name,status:'skipped',reason:'unsafe_temp_type'});return;}
      if(current-tempStat.mtimeMs<minAgeMs){summary.skipped++;summary.actions.push({file:name,status:'skipped',reason:'too_young'});return;}
    }
    const ownerState=await ownership(ownerRead.metadata,options);
    if(!ownerState.dead){summary.skipped++;summary.actions.push({file:name,status:'skipped',reason:ownerState.reason});return;}
    const lock=await acquireCleanLock(tempPath,fs,current,minAgeMs);
    if(lock.status==='busy'){summary.skipped++;summary.actions.push({file:name,status:'skipped',reason:'cleanup_in_progress'});return;}
    if(lock.status==='failed'){summary.failed++;summary.actions.push({file:name,status:'failed',reason:'cleanup_lock_failed',code:lock.code});return;}
    try{
      // A temp that exists (e.g. unseen after truncation) must never lose its owner record alone.
      if(ownerOnly&&!tempStat){
        const ownerResult=await settleUnlink(ownerPath,fs);
        if(ownerResult.status==='failed'){summary.failed++;summary.actions.push({file:name,status:'failed',reason:'owner_unlink_failed',code:ownerResult.code});}
        else if(ownerResult.status==='removed'){summary.actions.push({file:name,status:'cleaned',reason:'stale_owner_metadata'});}
        else{summary.skipped++;summary.actions.push({file:name,status:'skipped',reason:'already_removed'});}
        return;
      }
      const tempResult=await settleUnlink(tempPath,fs);
      if(tempResult.status==='failed'){summary.failed++;summary.actions.push({file:name,status:'failed',reason:'temp_unlink_failed',code:tempResult.code});return;}
      const ownerResult=await settleUnlink(ownerPath,fs);
      if(ownerResult.status==='failed'){
        if(tempResult.status==='removed'){summary.removed++;summary.actions.push({file:name,status:'removed',reason:ownerState.reason,ownerCleanup:'failed',code:ownerResult.code});}
        else{summary.failed++;summary.actions.push({file:name,status:'failed',reason:'owner_unlink_failed',code:ownerResult.code});}
        return;
      }
      if(tempResult.status==='removed'){summary.removed++;summary.actions.push({file:name,status:'removed',reason:ownerState.reason});}
      else{summary.skipped++;summary.actions.push({file:name,status:'skipped',reason:'already_removed'});}
    }finally{try{await fs.unlink(lock.lockPath);}catch{}}  };
  for(const item of tempEntries)await processCandidate(item);
  for(const key of ownerEntries)if(!seenOwners.has(key)){const [matchPurpose,id]=key.split('/');const ownerFile=names(matchPurpose,id).owner;await processCandidate({purpose:matchPurpose,id,name:ownerFile,ownerOnly:true});}
  return summary;
}

