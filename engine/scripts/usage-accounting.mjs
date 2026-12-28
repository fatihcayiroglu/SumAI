// Deterministic, concurrency-safe local task accounting.
// SECURITY NOTE: local quota enforcement is tamper-evident at best, not tamper-proof.
// A user who controls the machine can edit local state; authoritative enforcement for paid
// plans must happen in the commercial backend. This module provides honest, crash-recoverable
// client-side accounting with atomic reservation, commit and release semantics.
import {open,readFile,rename,unlink,mkdir,link,lstat} from 'node:fs/promises';
import {dirname,resolve} from 'node:path';
import {randomBytes} from 'node:crypto';
import {getPlan,monthWindow} from './plans.mjs';
import {isProcessAlive,syncDirectoryDurability} from './atomic-storage.mjs';
import {parseStrictJson} from './strict-json.mjs';

export const USAGE_SCHEMA_VERSION=1;
const TASK_ID=/^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const fail=code=>Object.assign(new Error(code),{code});
const isSafeTime=v=>Number.isSafeInteger(v)&&v>=0;
const emptyState=()=>({schemaVersion:USAGE_SCHEMA_VERSION,months:{},reservations:[],commits:[]});

export function validateTaskId(taskId){
  if(typeof taskId!=='string'||!TASK_ID.test(taskId))throw fail('invalid_task_id');
  return taskId;
}
function validateStored(raw){
  if(raw===null||typeof raw!=='object'||Array.isArray(raw))throw fail('usage_state_corrupt');
  if(Object.getPrototypeOf(raw)!==Object.prototype&&Object.getPrototypeOf(raw)!==null)throw fail('usage_state_corrupt');
  const keys=Reflect.ownKeys(raw);
  if(keys.length!==4||!['schemaVersion','months','reservations','commits'].every(k=>keys.includes(k)))throw fail('usage_state_corrupt');
  if(raw.schemaVersion!==USAGE_SCHEMA_VERSION)throw fail('usage_state_unsupported');
  const state=emptyState();
  if(raw.months===null||typeof raw.months!=='object'||Array.isArray(raw.months))throw fail('usage_state_corrupt');
  for(const key of Object.keys(raw.months)){
    if(!/^\d{4}-(0[1-9]|1[0-2])$/.test(key))throw fail('usage_state_corrupt');
    const m=raw.months[key];
    if(m===null||typeof m!=='object'||Array.isArray(m))throw fail('usage_state_corrupt');
    const mk=Reflect.ownKeys(m);
    if(mk.length!==2||!mk.includes('totalUsed')||!mk.includes('advancedUsed'))throw fail('usage_state_corrupt');
    if(!isSafeTime(m.totalUsed)||!isSafeTime(m.advancedUsed)||m.advancedUsed>m.totalUsed)throw fail('usage_state_corrupt');
    state.months[key]={totalUsed:m.totalUsed,advancedUsed:m.advancedUsed};
  }
  const readList=(list,fields,fn)=>{
    if(!Array.isArray(list))throw fail('usage_state_corrupt');
    const seen=new Set();
    for(const item of list){
      if(item===null||typeof item!=='object'||Array.isArray(item))throw fail('usage_state_corrupt');
      const ik=Reflect.ownKeys(item);
      if(ik.length!==fields.length||!fields.every(f=>ik.includes(f)))throw fail('usage_state_corrupt');
      fn(item);
      if(seen.has(item.taskId))throw fail('usage_state_corrupt');
      seen.add(item.taskId);
    }
  };
  readList(raw.reservations,['taskId','advanced','monthKey','leaseUntilMs'],item=>{
    if(typeof item.taskId!=='string'||!TASK_ID.test(item.taskId))throw fail('usage_state_corrupt');
    if(typeof item.advanced!=='boolean')throw fail('usage_state_corrupt');
    if(typeof item.monthKey!=='string'||!/^\d{4}-(0[1-9]|1[0-2])$/.test(item.monthKey))throw fail('usage_state_corrupt');
    if(!isSafeTime(item.leaseUntilMs))throw fail('usage_state_corrupt');
    state.reservations.push({taskId:item.taskId,advanced:item.advanced,monthKey:item.monthKey,leaseUntilMs:item.leaseUntilMs});
  });
  readList(raw.commits,['taskId','advanced','monthKey','committedAtMs'],item=>{
    if(typeof item.taskId!=='string'||!TASK_ID.test(item.taskId))throw fail('usage_state_corrupt');
    if(typeof item.advanced!=='boolean')throw fail('usage_state_corrupt');
    if(typeof item.monthKey!=='string'||!/^\d{4}-(0[1-9]|1[0-2])$/.test(item.monthKey))throw fail('usage_state_corrupt');
    if(!isSafeTime(item.committedAtMs))throw fail('usage_state_corrupt');
    state.commits.push({taskId:item.taskId,advanced:item.advanced,monthKey:item.monthKey,committedAtMs:item.committedAtMs});
  });
  for(const reservation of state.reservations){
    if(state.commits.some(c=>c.taskId===reservation.taskId))throw fail('usage_state_corrupt');
  }
  return state;
}
async function readState(path){
  let text;
  try{text=await readFile(path,'utf8');}
  catch(e){if(e&&e.code==='ENOENT')return emptyState();throw e;}
  let raw;
  try{raw=parseStrictJson(text);}catch{throw fail('usage_state_corrupt');}
  return validateStored(raw);
}
// The rename is the commit point; the directory must be flushed for the new
// state to survive a crash on POSIX. A genuine flush failure fails closed (the
// caller treats the operation as not done; on-disk state stays conservative:
// a reservation expires with its lease, a commit is still counted). A platform
// that cannot flush directories is reported as such in the result.
// RC87: lock ownership is re-checked immediately before the commit rename. A stale-lock
// cleaner that misjudged a live lock, or a file system without hard links, can make a
// holder lose its lock; the holder then fails closed (usage_lock_lost) instead of
// committing alongside a second holder. A residual window between this check and the
// rename remains; no Node.js API can make the check and the rename one step.
async function writeState(path,state,directorySync=syncDirectoryDurability,verifyHeld=async()=>{}){
  await mkdir(dirname(path),{recursive:true});
  const temp=path+'.tmp-'+process.pid+'-'+randomBytes(8).toString('hex');
  let handle;
  try{
    handle=await open(temp,'wx',0o600);
    await handle.writeFile(JSON.stringify(state)+'\n','utf8');
    await handle.sync();
    await handle.close();handle=null;
    await verifyHeld();
    await rename(temp,path);
  }catch(e){
    if(handle){try{await handle.close();}catch{}}
    try{await unlink(temp);}catch{}
    throw e;
  }
  let directory;
  try{directory=await directorySync(dirname(path));}catch{directory={status:'failed',code:'unknown_error'};}
  if(!directory||!['synced','unsupported','failed'].includes(directory.status))directory={status:'failed',code:'unknown_error'};
  if(directory.status==='failed')throw Object.assign(new Error('usage_durability_failed'),{code:'usage_durability_failed',directorySyncError:directory.code});
  return {contentSynced:true,directory:directory.status,guarantee:directory.status==='synced'?'crash_durable':'content_only'};
}
const inProcessLocks=new Map();
function runInProcess(key,fn){
  const previous=inProcessLocks.get(key)??Promise.resolve();
  const next=previous.catch(()=>{}).then(fn);
  inProcessLocks.set(key,next);
  next.finally(()=>{if(inProcessLocks.get(key)===next)inProcessLocks.delete(key);}).catch(()=>{});
  return next;
}
const pause=ms=>new Promise(r=>setTimeout(r,ms));
// Remove a stale lock only if it still holds the exact content judged stale. The lock is first
// moved aside atomically; if a live lock was moved by a concurrent cleaner it is restored.
async function removeStaleLock(lockPath,staleText){
  const aside=lockPath+'.stale-'+process.pid+'-'+randomBytes(8).toString('hex');
  try{await rename(lockPath,aside);}catch{return false;}
  let text=null;try{text=await readFile(aside,'utf8');}catch{}
  if(text===staleText){try{await unlink(aside);}catch{}return true;}
  try{await link(aside,lockPath);}catch{/* A newer holder already exists; never overwrite it. */}
  try{await unlink(aside);}catch{}
  return false;
}
async function acquireFileLock(lockPath,{now,maxWaitMs,staleMs}){
  // Wait budget uses a monotonic clock; staleness uses the account clock re-read on every pass.
  const started=performance.now(),token=randomBytes(16).toString('hex');
  let delay=4;
  for(;;){
    try{
      const handle=await open(lockPath,'wx',0o600);
      try{await handle.writeFile(JSON.stringify({pid:process.pid,createdAtMs:now(),token})+'\n','utf8');}
      finally{try{await handle.close();}catch{}}
      return token;
    }catch(e){
      if(!e||e.code!=='EEXIST')throw fail('usage_lock_failed');
      let staleText=null;
      try{
        const text=await readFile(lockPath,'utf8');
        let raw=null;try{raw=parseStrictJson(text);}catch{}
        if(raw&&typeof raw==='object'&&Number.isSafeInteger(raw.createdAtMs)){
          if(now()-raw.createdAtMs>staleMs){
            let alive='unknown';
            try{alive=isProcessAlive(raw.pid);}catch{}
            if(alive!==true)staleText=text;
          }
        }else{
          // Unreadable or partially written lock (crash between create and write): stale once its
          // filesystem age exceeds the stale window.
          const info=await lstat(lockPath);
          if(info.isFile()&&Date.now()-info.mtimeMs>staleMs)staleText=text;
        }
      }catch{/* Lock vanished or is unreadable right now; retry within the wait budget. */}
      if(staleText!==null&&await removeStaleLock(lockPath,staleText))continue;
      if(performance.now()-started+delay>maxWaitMs)throw fail('usage_lock_timeout');
      await pause(delay);
      delay=Math.min(50,delay*2);
    }
  }
}
async function releaseFileLock(lockPath,token){
  // Never delete a lock this holder does not own (e.g. one reclaimed by another process).
  let raw=null;
  try{raw=parseStrictJson(await readFile(lockPath,'utf8'));}catch{return;}
  if(raw&&typeof raw==='object'&&raw.token===token){try{await unlink(lockPath);}catch{}}
}
async function withLock(path,options,fn){
  const key=resolve(path);
  return runInProcess(key,async()=>{
    const lockPath=path+'.lock';
    await mkdir(dirname(path),{recursive:true});
    const token=await acquireFileLock(lockPath,{now:options.now,maxWaitMs:options.lockTimeoutMs,staleMs:options.lockStaleMs});
    const verifyHeld=async()=>{
      let raw=null;try{raw=parseStrictJson(await readFile(lockPath,'utf8'));}catch{}
      if(!raw||typeof raw!=='object'||raw.token!==token)throw fail('usage_lock_lost');
    };
    try{return await fn(verifyHeld);}
    finally{await releaseFileLock(lockPath,token);}
  });
}
function pruneExpired(state,nowMs){
  const kept=state.reservations.filter(r=>r.leaseUntilMs>nowMs);
  const released=state.reservations.length-kept.length;
  state.reservations=kept;
  return released;
}
function monthOf(state,nowMs){
  const current=monthWindow(nowMs).key;
  let latest=current;
  for(const key of Object.keys(state.months))if(key>latest)latest=key;
  if(!state.months[latest])state.months[latest]={totalUsed:0,advancedUsed:0};
  return latest;
}
function usageFor(state,monthKey){
  const m=state.months[monthKey]??{totalUsed:0,advancedUsed:0};
  let reserved=0,reservedAdvanced=0;
  for(const r of state.reservations){if(r.monthKey===monthKey){reserved++;if(r.advanced)reservedAdvanced++;}}
  return {totalUsed:m.totalUsed,advancedUsed:m.advancedUsed,reserved,reservedAdvanced};
}

export function createUsageAccount(options={}){
  if(options===null||typeof options!=='object'||Array.isArray(options))throw fail('invalid_usage_options');
  const path=options.path;
  if(typeof path!=='string'||!path||path.includes('\0'))throw fail('invalid_usage_path');
  const plan=getPlan(options.planId);
  const now=options.now??Date.now;
  if(typeof now!=='function')throw fail('invalid_usage_options');
  const leaseMs=options.leaseMs??15*60*1000;
  const lockTimeoutMs=options.lockTimeoutMs??5000;
  const lockStaleMs=options.lockStaleMs??30000;
  const directorySync=options.directorySync??syncDirectoryDurability;
  if(typeof directorySync!=='function')throw fail('invalid_usage_options');
  if(!Number.isSafeInteger(leaseMs)||leaseMs<1000||leaseMs>24*60*60*1000)throw fail('invalid_usage_lease');
  if(!Number.isSafeInteger(lockTimeoutMs)||lockTimeoutMs<10||lockTimeoutMs>60000)throw fail('invalid_lock_timeout');
  if(!Number.isSafeInteger(lockStaleMs)||lockStaleMs<1000||lockStaleMs>600000)throw fail('invalid_lock_stale');
  const limits={total:plan.totalTasksPerMonth,advanced:plan.advancedTasksPerMonth};
  const clock=()=>{const v=now();if(!Number.isSafeInteger(v)||v<0)throw fail('invalid_time');return v;};
  let held=null;
  const operation=(fn,{prune=true}={})=>withLock(path,{now:clock,lockTimeoutMs,lockStaleMs},async verifyHeld=>{
    held=verifyHeld;
    try{
      const nowMs=clock();
      const state=await readState(path);
      if(prune)pruneExpired(state,nowMs);
      return await fn(state,nowMs);
    }finally{held=null;}
  });
  const commitState=(state)=>writeState(path,state,directorySync,held??undefined);
  const remaining=(state,monthKey)=>{
    if(limits.total===null)return {total:null,advanced:null};
    const u=usageFor(state,monthKey);
    return {
      total:Math.max(0,limits.total-(u.totalUsed+u.reserved)),
      advanced:Math.max(0,limits.advanced-(u.advancedUsed+u.reservedAdvanced))
    };
  };
  return Object.freeze({
    planId:plan.id,
    limits:Object.freeze({...limits}),
    async reserve(taskId,{advanced=false}={}){
      validateTaskId(taskId);
      if(typeof advanced!=='boolean')throw fail('invalid_task_kind');
      return operation(async(state,nowMs)=>{
        const monthKey=monthOf(state,nowMs);
        const committed=state.commits.find(c=>c.taskId===taskId);
        if(committed){
          return {status:'already_committed',taskId,advanced:committed.advanced,monthKey:committed.monthKey,remaining:remaining(state,monthKey)};
        }
        const existing=state.reservations.find(r=>r.taskId===taskId);
        if(existing){
          return {status:'already_reserved',taskId,advanced:existing.advanced,monthKey:existing.monthKey,leaseUntilMs:existing.leaseUntilMs,remaining:remaining(state,monthKey)};
        }
        const u=usageFor(state,monthKey);
        if(limits.total!==null){
          if(u.totalUsed+u.reserved+1>limits.total)throw fail('task_quota_exceeded');
          if(advanced&&u.advancedUsed+u.reservedAdvanced+1>limits.advanced)throw fail('advanced_quota_exceeded');
        }
        const leaseUntilMs=nowMs+leaseMs;
        state.reservations.push({taskId,advanced,monthKey,leaseUntilMs});
        const durability=await commitState(state);
        return {status:'reserved',taskId,advanced,monthKey,leaseUntilMs,remaining:remaining(state,monthKey),durability};
      });
    },
    async commit(taskId){
      validateTaskId(taskId);
      return operation(async(state,nowMs)=>{
        const committed=state.commits.find(c=>c.taskId===taskId);
        if(committed){
          return {status:'already_committed',taskId,advanced:committed.advanced,monthKey:committed.monthKey};
        }
        const index=state.reservations.findIndex(r=>r.taskId===taskId);
        if(index<0)throw fail('reservation_missing');
        const [reservation]=state.reservations.splice(index,1);
        const month=state.months[reservation.monthKey]??(state.months[reservation.monthKey]={totalUsed:0,advancedUsed:0});
        month.totalUsed+=1;
        if(reservation.advanced)month.advancedUsed+=1;
        state.commits.push({taskId,advanced:reservation.advanced,monthKey:reservation.monthKey,committedAtMs:nowMs});
        const durability=await commitState(state);
        return {status:'committed',taskId,advanced:reservation.advanced,monthKey:reservation.monthKey,remaining:remaining(state,reservation.monthKey),durability};
      });
    },
    async release(taskId){
      validateTaskId(taskId);
      return operation(async(state)=>{
        if(state.commits.some(c=>c.taskId===taskId))return {status:'already_committed',taskId};
        const index=state.reservations.findIndex(r=>r.taskId===taskId);
        if(index<0)return {status:'not_reserved',taskId};
        state.reservations.splice(index,1);
        const durability=await commitState(state);
        return {status:'released',taskId,durability};
      });
    },
    async recover(){
      return operation(async(state,nowMs)=>{
        const released=pruneExpired(state,nowMs);
        const monthKey=monthOf(state,nowMs);
        const [year,month]=monthKey.split('-').map(Number);
        const prev=(month===1?`${year-1}-12`:`${year}-${String(month-1).padStart(2,'0')}`);
        const before=state.commits.length;
        state.commits=state.commits.filter(c=>c.monthKey===monthKey||c.monthKey===prev).slice(-5000);        const durability=await commitState(state);
        return {status:'recovered',releasedReservations:released,prunedCommits:before-state.commits.length,activeReservations:state.reservations.length,durability};
      },{prune:false});
    },
    async snapshot(){
      return operation(async(state,nowMs)=>{
        const monthKey=monthOf(state,nowMs);
        return {status:'ok',plan:plan.id,...usageFor(state,monthKey),monthKey,remaining:remaining(state,monthKey),limits:{...limits}};
      });
    }
  });
}


