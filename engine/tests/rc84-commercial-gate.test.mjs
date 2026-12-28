import test from 'node:test';
import assert from 'node:assert/strict';
import {generateKeyPairSync} from 'node:crypto';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {signEntitlement} from '../scripts/license.mjs';
import {createUsageAccount} from '../scripts/usage-accounting.mjs';
import {executeGatedTask} from '../scripts/commercial-gate.mjs';

const {publicKey,privateKey}=generateKeyPairSync('ed25519');
const NOW=1_800_000_000_000;
const publicKeys={k1:publicKey};
const basePayload=(plan,more={})=>({schemaVersion:1,licenseId:'lic-1',plan,issuedAt:NOW-1000,expiresAt:plan==='founder_lifetime'?null:NOW+86_400_000,keyId:'k1',deviceId:null,...more});
const entitlement=(plan,more={})=>signEntitlement(basePayload(plan,more),privateKey,'k1');
const licenseOptions=(more={})=>({publicKeys,nowMs:NOW,graceMs:0,...more});
async function withAccount(planId,fn){
  const dir=await mkdtemp(join(tmpdir(),'sumai-gate-'));
  try{const account=createUsageAccount({path:join(dir,'usage.json'),planId,now:()=>NOW,leaseMs:60000});return await fn(account);}finally{await rm(dir,{recursive:true,force:true});}
}
const baseTask=(account,more={})=>({taskId:'task-1',account,envelope:entitlement('free'),licenseOptions:licenseOptions(),estimateUsd:0.01,spendPolicy:{perTaskLimitUsd:1,dailyLimitUsd:5,monthlyLimitUsd:20},execute:async()=>({ok:true}),...more});

test('Free entitlement completes a standard task and commits exactly one usage unit',()=>withAccount('free',async account=>{
  let calls=0;
  const out=await executeGatedTask(baseTask(account,{execute:async()=>{calls++;return {text:'answer'};}}));
  assert.equal(out.status,'completed');assert.equal(out.plan,'free');assert.equal(calls,1);
  const snap=await account.snapshot();assert.equal(snap.totalUsed,1);assert.equal(snap.advancedUsed,0);assert.equal(snap.reserved,0);
}));

test('advanced task consumes one total and one advanced unit on Free',()=>withAccount('free',async account=>{
  await executeGatedTask(baseTask(account,{advanced:true}));
  const snap=await account.snapshot();assert.equal(snap.totalUsed,1);assert.equal(snap.advancedUsed,1);
}));

test('feature gate blocks Pro-only features on Free and allows them on Pro',()=>withAccount('free',async account=>{
  let calls=0;
  await assert.rejects(executeGatedTask(baseTask(account,{feature:'customJudgeRubrics',execute:async()=>{calls++;}})),{code:'feature_not_entitled'});
  assert.equal(calls,0);assert.equal((await account.snapshot()).reserved,0);
  await assert.rejects(executeGatedTask(baseTask(account,{feature:'noSuchFeature'})),{code:'invalid_feature'});
  await withAccount('pro_monthly',async pro=>{
    const out=await executeGatedTask(baseTask(pro,{envelope:entitlement('pro_monthly'),feature:'customJudgeRubrics'}));
    assert.equal(out.status,'completed');assert.equal((await pro.snapshot()).totalUsed,1);
  });
}));

test('invalid, expired, revoked and device-mismatched entitlements fail closed before reservation',()=>withAccount('free',async account=>{
  const good=entitlement('free');
  // Flip one bit of R deterministically. (Replacing the last two base64url characters with 'AA' was a
  // no-op for ~1 in 16 keys, because the top bits of an Ed25519 S value's last byte are usually zero.)
  const flipped=Buffer.from(good.signature,'base64url');flipped[0]^=0x01;
  const tampered={...good,signature:flipped.toString('base64url')};
  assert.notEqual(tampered.signature,good.signature);
  await assert.rejects(executeGatedTask(baseTask(account,{envelope:tampered})),{code:'entitlement_required'});
  const expired=entitlement('pro_monthly',{issuedAt:NOW-10_000_000,expiresAt:NOW-5000});
  await assert.rejects(executeGatedTask(baseTask(account,{envelope:expired})),error=>error.code==='entitlement_required'&&error.reason==='expired');
  await assert.rejects(executeGatedTask(baseTask(account,{licenseOptions:licenseOptions({revoked:['lic-1']})})),{code:'entitlement_required'});
  const bound=entitlement('pro_monthly',{deviceId:'device-12345678'});
  await assert.rejects(executeGatedTask(baseTask(account,{envelope:bound})),error=>error.code==='entitlement_required'&&error.reason==='device_mismatch');
  await assert.rejects(executeGatedTask(baseTask(account,{envelope:bound,licenseOptions:licenseOptions({deviceId:'device-12345678'})})),{code:'plan_mismatch'});
  const snap=await account.snapshot();assert.equal(snap.reserved,0);assert.equal(snap.totalUsed,0);
}));

test('spend limits reject before reservation and explicit approval permits the task',()=>withAccount('free',async account=>{
  let calls=0;
  await assert.rejects(executeGatedTask(baseTask(account,{estimateUsd:0.5,spendPolicy:{perTaskLimitUsd:0.1},execute:async()=>{calls++;}})),{code:'spend_limit_exceeded'});
  assert.equal(calls,0);assert.equal((await account.snapshot()).reserved,0);
  const out=await executeGatedTask(baseTask(account,{estimateUsd:0.5,spendPolicy:{perTaskLimitUsd:0.1},approved:true,execute:async()=>{calls++;return {ok:true};}}));
  assert.equal(out.spend.reason,'explicit_approval');assert.equal(calls,1);
}));

test('failed execution releases the reservation and retry with same taskId succeeds once',()=>withAccount('free',async account=>{
  await assert.rejects(executeGatedTask(baseTask(account,{execute:async()=>{throw Object.assign(new Error('down'),{code:'provider_down'});}})),{code:'provider_down'});
  let snap=await account.snapshot();assert.equal(snap.totalUsed,0);assert.equal(snap.reserved,0);
  let calls=0;
  const out=await executeGatedTask(baseTask(account,{execute:async()=>{calls++;return {ok:true};}}));
  assert.equal(out.status,'completed');assert.equal(calls,1);
  snap=await account.snapshot();assert.equal(snap.totalUsed,1);
}));

test('committed and actively reserved task ids are idempotent and never re-execute',()=>withAccount('free',async account=>{
  let calls=0;
  await executeGatedTask(baseTask(account,{taskId:'done-1',execute:async()=>{calls++;return 'first';}}));
  const again=await executeGatedTask(baseTask(account,{taskId:'done-1',execute:async()=>{calls++;return 'second';}}));
  assert.equal(again.status,'already_committed');assert.equal(again.executed,false);assert.equal(calls,1);
  await account.reserve('active-1');
  const active=await executeGatedTask(baseTask(account,{taskId:'active-1',execute:async()=>{calls++;}}));
  assert.equal(active.status,'already_reserved');assert.equal(active.executed,false);assert.equal(calls,1);
}));

test('concurrent advanced tasks cannot bypass the 20-task Free allowance',()=>withAccount('free',async account=>{
  let executed=0;
  const runs=Array.from({length:30},(_,i)=>executeGatedTask(baseTask(account,{taskId:'adv-'+i,advanced:true,execute:async()=>{executed++;return i;}})).then(()=>true,error=>error.code==='advanced_quota_exceeded'?false:Promise.reject(error)));
  const outcomes=await Promise.all(runs);
  assert.equal(outcomes.filter(Boolean).length,20);assert.equal(outcomes.filter(x=>!x).length,10);assert.equal(executed,20);
  const snap=await account.snapshot();assert.equal(snap.totalUsed,20);assert.equal(snap.advancedUsed,20);assert.equal(snap.reserved,0);
}));
