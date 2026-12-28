import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,rm,writeFile,unlink} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {createUsageAccount,validateTaskId} from '../scripts/usage-accounting.mjs';

async function inTemp(fn){const dir=await mkdtemp(join(tmpdir(),'sumai-usage-'));try{return await fn(dir);}finally{await rm(dir,{recursive:true,force:true});}}
const t0=Date.UTC(2026,0,10);
const day=24*60*60*1000;

test('free plan: one task counts once, advanced consumes both allowances',()=>inTemp(async dir=>{
  let clock=t0;
  const acct=createUsageAccount({path:join(dir,'usage.json'),planId:'free',now:()=>clock});
  const r1=await acct.reserve('task-1');
  assert.equal(r1.status,'reserved');
  assert.deepEqual(r1.remaining,{total:99,advanced:20});
  await acct.commit('task-1');
  const r2=await acct.reserve('task-2',{advanced:true});
  assert.deepEqual(r2.remaining,{total:98,advanced:19});
  await acct.commit('task-2');
  const snap=await acct.snapshot();
  assert.equal(snap.totalUsed,2);
  assert.equal(snap.advancedUsed,1);
  assert.equal(snap.reserved,0);
  assert.deepEqual(snap.remaining,{total:98,advanced:19});
}));

test('pro and founder plans have unlimited task accounting',()=>inTemp(async dir=>{
  for(const planId of ['pro_monthly','pro_annual','founder_lifetime']){
    const acct=createUsageAccount({path:join(dir,planId+'.json'),planId});
    const r=await acct.reserve('task-'+planId,{advanced:true});
    assert.equal(r.remaining.total,null);
    assert.equal(r.remaining.advanced,null);
    assert.deepEqual(acct.limits,{total:null,advanced:null});
  }
}));

test('failed and cancelled tasks release their reservation without consuming quota',()=>inTemp(async dir=>{
  const acct=createUsageAccount({path:join(dir,'usage.json'),planId:'free',now:()=>t0});
  await acct.reserve('fail-1',{advanced:true});
  const s1=await acct.snapshot();
  assert.deepEqual(s1.remaining,{total:99,advanced:19});
  assert.equal((await acct.release('fail-1')).status,'released');
  assert.equal((await acct.release('fail-1')).status,'not_reserved');
  const s2=await acct.snapshot();
  assert.equal(s2.totalUsed,0);
  assert.equal(s2.advancedUsed,0);
  assert.deepEqual(s2.remaining,{total:100,advanced:20});
}));

test('reserve, commit and release are idempotent per task id',()=>inTemp(async dir=>{
  const acct=createUsageAccount({path:join(dir,'usage.json'),planId:'free',now:()=>t0});
  await acct.reserve('task-A',{advanced:true});
  const again=await acct.reserve('task-A',{advanced:true});
  assert.equal(again.status,'already_reserved');
  assert.deepEqual((await acct.snapshot()).remaining,{total:99,advanced:19});
  await acct.commit('task-A');
  assert.equal((await acct.commit('task-A')).status,'already_committed');
  assert.equal((await acct.release('task-A')).status,'already_committed');
  assert.equal((await acct.reserve('task-A')).status,'already_committed');
  const snap=await acct.snapshot();
  assert.equal(snap.totalUsed,1);
  assert.equal(snap.advancedUsed,1);
  assert.deepEqual(snap.remaining,{total:99,advanced:19});
  await assert.rejects(acct.commit('unknown'),{code:'reservation_missing'});
}));

test('concurrent reservations cannot bypass the 20 advanced and 100 total limits',()=>inTemp(async dir=>{
  const path=join(dir,'usage.json');
  const a=createUsageAccount({path,planId:'free',now:()=>t0});
  const b=createUsageAccount({path,planId:'free',now:()=>t0});
  const advanced=await Promise.allSettled(Array.from({length:30},(_,i)=>(i%2?a:b).reserve('adv-'+i,{advanced:true})));
  assert.equal(advanced.filter(r=>r.status==='fulfilled').length,20);
  const rejected=advanced.filter(r=>r.status==='rejected');
  assert.equal(rejected.length,10);
  for(const r of rejected)assert.equal(r.reason.code,'advanced_quota_exceeded');
  const snap=await a.snapshot();
  assert.equal(snap.reserved,20);
  assert.equal(snap.remaining.total,80);
  assert.equal(snap.remaining.advanced,0);
  const standard=await Promise.allSettled(Array.from({length:90},(_,i)=>(i%2?b:a).reserve('std-'+i)));
  assert.equal(standard.filter(r=>r.status==='fulfilled').length,80);
  assert.equal(standard.filter(r=>r.status==='rejected').length,10);
  for(const r of standard.filter(x=>x.status==='rejected'))assert.equal(r.reason.code,'task_quota_exceeded');
  assert.equal((await a.snapshot()).remaining.total,0);
}));

test('completed tasks count toward the 100 total limit',()=>inTemp(async dir=>{
  let clock=t0;
  const acct=createUsageAccount({path:join(dir,'usage.json'),planId:'free',now:()=>clock});
  for(let i=0;i<100;i++){await acct.reserve('t-'+i);await acct.commit('t-'+i);}
  await assert.rejects(acct.reserve('t-100'),{code:'task_quota_exceeded'});
  assert.equal((await acct.snapshot()).remaining.total,0);
}));

test('interrupted reservations expire and recover safely',()=>inTemp(async dir=>{
  let clock=t0;
  const path=join(dir,'usage.json');
  const acct=createUsageAccount({path,planId:'free',now:()=>clock,leaseMs:5000});
  await acct.reserve('crashed-task',{advanced:true});
  clock=t0+6000;
  await assert.rejects(acct.commit('crashed-task'),{code:'reservation_missing'});
  const rec=await acct.recover();
  assert.equal(rec.releasedReservations,1);
  assert.equal(rec.activeReservations,0);
  const snap=await acct.snapshot();
  assert.deepEqual(snap.remaining,{total:100,advanced:20});
  assert.equal((await acct.reserve('crashed-task')).status,'reserved');
}));

test('monthly quota resets only on forward UTC month rollover',()=>inTemp(async dir=>{
  let clock=Date.UTC(2026,0,31,23,59);
  const acct=createUsageAccount({path:join(dir,'usage.json'),planId:'free',now:()=>clock});
  for(let i=0;i<5;i++){await acct.reserve('jan-'+i);await acct.commit('jan-'+i);}
  clock=Date.UTC(2026,1,1,0,1);
  let snap=await acct.snapshot();
  assert.equal(snap.monthKey,'2026-02');
  assert.equal(snap.totalUsed,0);
  assert.deepEqual(snap.remaining,{total:100,advanced:20});
  await acct.reserve('feb-1');await acct.commit('feb-1');
  // Clock moved backwards into January must not reset or double-count February usage.
  clock=Date.UTC(2026,0,15);
  snap=await acct.snapshot();
  assert.equal(snap.monthKey,'2026-02');
  assert.equal(snap.totalUsed,1);
  await acct.reserve('feb-2');
  assert.equal((await acct.snapshot()).reserved,1);
}));

test('reservations made before rollover commit to their original month',()=>inTemp(async dir=>{
  let clock=Date.UTC(2026,2,31,23,59);
  const acct=createUsageAccount({path:join(dir,'usage.json'),planId:'free',now:()=>clock});
  await acct.reserve('late-task',{advanced:true});
  clock=Date.UTC(2026,3,1,0,1);
  const c=await acct.commit('late-task');
  assert.equal(c.monthKey,'2026-03');
  const snap=await acct.snapshot();
  assert.equal(snap.monthKey,'2026-04');
  assert.equal(snap.totalUsed,0);
  assert.equal(snap.remaining.total,100);
}));

test('corrupt state fails closed instead of silently resetting quotas',()=>inTemp(async dir=>{
  const path=join(dir,'usage.json');
  await writeFile(path,'{not-json');
  const acct=createUsageAccount({path,planId:'free',now:()=>t0});
  await assert.rejects(acct.reserve('task-1'),{code:'usage_state_corrupt'});
  await writeFile(path,JSON.stringify({schemaVersion:1,months:{},reservations:[],commits:[],extra:1}));
  await assert.rejects(acct.snapshot(),{code:'usage_state_corrupt'});
  await writeFile(path,JSON.stringify({schemaVersion:1,months:{'2026-01':{totalUsed:-1,advancedUsed:0}},reservations:[],commits:[]}));
  await assert.rejects(acct.snapshot(),{code:'usage_state_corrupt'});
}));

test('stale lock from a dead process is reclaimed',()=>inTemp(async dir=>{
  const path=join(dir,'usage.json');
  const lockPath=path+'.lock';
  await writeFile(lockPath,JSON.stringify({pid:999998,createdAtMs:t0-60000}));
  const acct=createUsageAccount({path,planId:'free',now:()=>t0,lockStaleMs:1000,lockTimeoutMs:1000});
  const r=await acct.reserve('task-lock');
  assert.equal(r.status,'reserved');
  await assert.rejects(readFile(lockPath,'utf8'));
}));

test('invalid task ids, options and paths are rejected',()=>inTemp(async dir=>{
  assert.throws(()=>validateTaskId(''),{code:'invalid_task_id'});
  assert.throws(()=>validateTaskId('../x'),{code:'invalid_task_id'});
  assert.throws(()=>validateTaskId(null),{code:'invalid_task_id'});
  assert.throws(()=>createUsageAccount({path:'',planId:'free'}),{code:'invalid_usage_path'});
  assert.throws(()=>createUsageAccount({path:join(dir,'a'),planId:'enterprise'}),{code:'invalid_plan'});
  const acct=createUsageAccount({path:join(dir,'usage.json'),planId:'free',now:()=>t0});
  await assert.rejects(acct.reserve('bad id'),{code:'invalid_task_id'});
  await assert.rejects(acct.reserve('ok-id',{advanced:'yes'}),{code:'invalid_task_kind'});
}));

