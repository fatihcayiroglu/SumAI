import test from 'node:test';
import assert from 'node:assert/strict';
import {generateKeyPairSync} from 'node:crypto';
import {mkdtemp,rm,writeFile,readFile,utimes} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {writeFileSync} from 'node:fs';
import {signEntitlement,verifyEntitlement} from '../scripts/license.mjs';
import {createUsageAccount} from '../scripts/usage-accounting.mjs';
import {authorizeSpend,validateSpendPolicy} from '../scripts/cost-policy.mjs';
import {executeGatedTask} from '../scripts/commercial-gate.mjs';
import {runCommercialRace} from '../scripts/task-orchestrator.mjs';

const {publicKey,privateKey}=generateKeyPairSync('ed25519');
const NOW=1_800_000_000_000;
const entitlement=(plan='free',more={})=>signEntitlement({schemaVersion:1,licenseId:'lic-rc85',plan,issuedAt:NOW-1000,expiresAt:NOW+86_400_000,keyId:'k1',deviceId:null,...more},privateKey,'k1');
const licenseOptions={publicKeys:{k1:publicKey},nowMs:NOW,graceMs:0};
async function inTemp(fn){const dir=await mkdtemp(join(tmpdir(),'sumai-rc85-'));try{return await fn(dir);}finally{await rm(dir,{recursive:true,force:true});}}
const ollama=text=>new Response(JSON.stringify({message:{content:text},done:true,done_reason:'stop'}));
const chat=()=>new Response(JSON.stringify({choices:[{message:{content:'x'},finish_reason:'stop'}],usage:{prompt_tokens:4,completion_tokens:3}}));

test('usage lock wait honours lockTimeoutMs while a live holder keeps the lock',()=>inTemp(async dir=>{
  const path=join(dir,'usage.json');
  await writeFile(path+'.lock',JSON.stringify({pid:process.pid,createdAtMs:Date.now()})+'\n');
  const acct=createUsageAccount({path,planId:'free',lockTimeoutMs:150});
  const started=performance.now();
  const outcome=await Promise.race([acct.reserve('t-lock').then(()=>'reserved',e=>e.code),new Promise(r=>setTimeout(()=>r('hang'),3000).unref())]);
  assert.equal(outcome,'usage_lock_timeout');
  assert.ok(performance.now()-started<2000);
  assert.ok(JSON.parse(await readFile(path+'.lock','utf8')).pid===process.pid,'live holder lock must stay');
}));

test('a lock whose live holder appears after the wait started can still become stale and be reclaimed',()=>inTemp(async dir=>{
  const path=join(dir,'usage.json');let clock=NOW;
  await writeFile(path+'.lock',JSON.stringify({pid:999998,createdAtMs:NOW})+'\n');
  const acct=createUsageAccount({path,planId:'free',now:()=>clock,lockStaleMs:1000,lockTimeoutMs:2000});
  setTimeout(()=>{clock=NOW+5000;},40);
  assert.equal((await acct.reserve('t-age')).status,'reserved');
}));

test('an empty lock left by a crash between create and write is reclaimed after the stale window',()=>inTemp(async dir=>{
  const path=join(dir,'usage.json');
  await writeFile(path+'.lock','');
  const old=new Date(Date.now()-120000);await utimes(path+'.lock',old,old);
  const acct=createUsageAccount({path,planId:'free',lockStaleMs:1000,lockTimeoutMs:1000});
  assert.equal((await acct.reserve('t-empty')).status,'reserved');
  await assert.rejects(readFile(path+'.lock','utf8'));
}));

test('usage operation never deletes a lock that another holder now owns',()=>inTemp(async dir=>{
  const path=join(dir,'usage.json');
  const foreign=JSON.stringify({pid:process.pid,createdAtMs:NOW,token:'another-holder'})+'\n';
  let calls=0;
  // The clock is read once while taking the lock and again inside the critical section; at that
  // point another holder replaces the lock (as after a stale reclaim elsewhere).
  const acct=createUsageAccount({path,planId:'free',now:()=>{if(++calls===2)writeFileSync(path+'.lock',foreign);return NOW;}});
  assert.equal((await acct.snapshot()).status,'ok');
  assert.equal(await readFile(path+'.lock','utf8'),foreign);
}));

test('usage state with months stored as an array is corrupt, not an empty month table',()=>inTemp(async dir=>{
  const path=join(dir,'usage.json');
  await writeFile(path,JSON.stringify({schemaVersion:1,months:[],reservations:[],commits:[]}));
  await assert.rejects(createUsageAccount({path,planId:'free',now:()=>NOW}).snapshot(),{code:'usage_state_corrupt'});
}));

test('spend policy ignores inherited and prototype-polluted limits',()=>{
  const inherited=Object.create({perTaskLimitUsd:Infinity});
  assert.deepEqual({...validateSpendPolicy(inherited)},{perTaskLimitUsd:null,dailyLimitUsd:null,monthlyLimitUsd:null});
  Object.prototype.dailyLimitUsd=1e12;
  try{
    const r=authorizeSpend({estimateUsd:5,policy:{perTaskLimitUsd:1}});
    assert.equal(r.allowed,false);assert.deepEqual(r.breaches.map(b=>b.scope),['task']);
    assert.equal(validateSpendPolicy({}).dailyLimitUsd,null);
  }finally{delete Object.prototype.dailyLimitUsd;}
});

test('entitlement is rejected when the clock is before its signed issue time',()=>{
  const e=entitlement('pro_monthly',{issuedAt:NOW+365*86_400_000,expiresAt:NOW+400*86_400_000});
  const r=verifyEntitlement(e,licenseOptions);
  assert.equal(r.valid,false);assert.equal(r.reason,'clock_before_issue');
  // Small skew is tolerated, and the skew bound itself is validated.
  assert.equal(verifyEntitlement(entitlement('pro_monthly',{issuedAt:NOW+60_000}),licenseOptions).status,'active');
  assert.equal(verifyEntitlement(entitlement('pro_monthly',{issuedAt:NOW+60_000}),{...licenseOptions,maxClockSkewMs:0}).reason,'clock_before_issue');
  assert.equal(verifyEntitlement(entitlement(),{...licenseOptions,maxClockSkewMs:-1}).reason,'invalid_clock_skew');
});

test('multi-target race cannot be downgraded to a standard task by the caller',()=>inTemp(async dir=>{
  const account=createUsageAccount({path:join(dir,'usage.json'),planId:'free',now:()=>NOW,leaseMs:60000});
  let calls=0;
  await assert.rejects(runCommercialRace({input:{prompt:'q',targets:[{id:'a',provider:'ollama',model:'m1'},{id:'b',provider:'ollama',model:'m2'}],allowCloud:false},taskId:'r85-adv',envelope:entitlement(),licenseOptions,account,spendPolicy:{},advanced:false,env:{},raceOptions:{fetcher:async()=>{calls++;return ollama('a');}}}),{code:'invalid_task_kind'});
  assert.equal(calls,0);
  const single=await runCommercialRace({input:{prompt:'q',targets:[{id:'a',provider:'ollama',model:'m1'}],allowCloud:false},taskId:'r85-up',envelope:entitlement(),licenseOptions,account,spendPolicy:{},advanced:true,env:{},raceOptions:{fetcher:async()=>ollama('a')}});
  assert.equal(single.status,'completed');assert.equal((await account.snapshot()).advancedUsed,1);
}));

test('an explicit estimate cannot lower a determinable planned cloud estimate below spend limits',()=>inTemp(async dir=>{
  const account=createUsageAccount({path:join(dir,'usage.json'),planId:'free',now:()=>NOW,leaseMs:60000});
  const env={SUMAI_OPENAI_MODEL:'m',OPENAI_API_KEY:'fixture-openai-key'};
  const input={prompt:'q',providers:['openai'],allowCloud:true,maxTokens:100,rates:{openai:{inputUsdPerMillion:1000,outputUsdPerMillion:1000}}};
  let calls=0;
  for(const estimateUsd of [undefined,0,0.001]){
    await assert.rejects(runCommercialRace({input,taskId:'r85-est',envelope:entitlement(),licenseOptions,account,spendPolicy:{perTaskLimitUsd:0.01},estimateUsd,env,raceOptions:{fetcher:async()=>{calls++;return chat();}}}),{code:'spend_limit_exceeded'});
  }
  assert.equal(calls,0);
  await assert.rejects(runCommercialRace({input,taskId:'r85-est',envelope:entitlement(),licenseOptions,account,spendPolicy:{},estimateUsd:-1,env,raceOptions:{fetcher:async()=>assert.fail('dispatch')}}),{code:'missing_price_estimate'});
  assert.equal((await account.snapshot()).reserved,0);
}));

test('the request planned and reserved is the request executed, even if the caller mutates it meanwhile',()=>inTemp(async dir=>{
  const real=createUsageAccount({path:join(dir,'usage.json'),planId:'free',now:()=>NOW,leaseMs:60000});
  const input={prompt:'original',targets:[{id:'a',provider:'ollama',model:'m1'}],allowCloud:false};
  const account={planId:'free',reserve:async(...a)=>{input.prompt='swapped';input.targets.push({id:'b',provider:'ollama',model:'m2'});return real.reserve(...a);},commit:real.commit,release:real.release};
  const seen=[];
  const out=await runCommercialRace({input,taskId:'r85-toctou',envelope:entitlement(),licenseOptions,account,spendPolicy:{},env:{},raceOptions:{fetcher:async(url,init)=>{seen.push(JSON.parse(init.body));return ollama('a');}}});
  assert.equal(out.status,'completed');assert.equal(seen.length,1);
  assert.equal(JSON.stringify(seen[0]).includes('swapped'),false);assert.equal(JSON.stringify(seen[0]).includes('original'),true);
}));

test('a commit failure after execution keeps the result and marks the task as executed',async()=>{
  const account={planId:'free',reserve:async()=>({status:'reserved'}),commit:async()=>{throw Object.assign(new Error('reservation_missing'),{code:'reservation_missing'});},release:async()=>({status:'released'})};
  const error=await executeGatedTask({taskId:'g85',envelope:entitlement(),licenseOptions,account,estimateUsd:0,execute:async()=>({answer:42})}).then(()=>assert.fail('committed'),e=>e);
  assert.equal(error.code,'reservation_missing');assert.equal(error.executed,true);assert.deepEqual(error.result,{answer:42});
});
