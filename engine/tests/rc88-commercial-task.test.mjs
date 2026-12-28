import test from 'node:test';
import assert from 'node:assert/strict';
import {generateKeyPairSync} from 'node:crypto';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {signEntitlement} from '../scripts/license.mjs';
import {createUsageAccount} from '../scripts/usage-accounting.mjs';
import {runCommercialTask,commercialTaskPlan,runCommercialRace,runCommercialCombined} from '../scripts/task-orchestrator.mjs';

const {publicKey,privateKey}=generateKeyPairSync('ed25519');
const NOW=1_800_000_000_000;
const licenseOptions={publicKeys:{k1:publicKey},nowMs:NOW,graceMs:0};
const entitlement=(plan='free')=>signEntitlement({schemaVersion:1,licenseId:'lic-task-1',plan,issuedAt:NOW-1000,expiresAt:NOW+86_400_000,keyId:'k1',deviceId:null},privateKey,'k1');
const spendPolicy={perTaskLimitUsd:1,dailyLimitUsd:5,monthlyLimitUsd:20};
const ollama=text=>new Response(JSON.stringify({message:{content:text},done:true,done_reason:'stop'}));
const chat=text=>new Response(JSON.stringify({choices:[{message:{content:text},finish_reason:'stop'}],usage:{prompt_tokens:4,completion_tokens:3}}));
const verdict=JSON.stringify({preferredLabel:'R1',rationale:'Both answer directly',synthesis:'42'});
const race2={prompt:'What is 6*7?',targets:[{id:'a',provider:'ollama',model:'alpha-local'},{id:'b',provider:'ollama',model:'beta-local'}],allowCloud:false};
const localReview={approved:true,judge:{provider:'lmstudio',model:'judge-local'}};
async function withAccount(fn,{planId='free',now=()=>NOW}={}){const dir=await mkdtemp(join(tmpdir(),'sumai-task-'));try{const account=createUsageAccount({path:join(dir,'usage.json'),planId,now,leaseMs:60000});return await fn(account,dir);}finally{await rm(dir,{recursive:true,force:true});}}
function fetcherLog(){const calls=[];const fetcher=async(url,init)=>{calls.push({url:String(url),body:String(init?.body??'')});return String(url).includes(':1234/')?chat(verdict):ollama('42');};return {calls,fetcher};}
const base=(account,more={})=>({taskId:'task-1',envelope:entitlement(),licenseOptions,account,spendPolicy,env:{},...more});

test('race plus explicitly approved judge is one logical task consuming exactly one unit',()=>withAccount(async account=>{
  const {calls,fetcher}=fetcherLog();
  const out=await runCommercialTask({...base(account),input:{race:race2,review:localReview},raceOptions:{fetcher},judgeOptions:{fetcher}});
  assert.equal(out.status,'completed');assert.equal(out.result.race.status,'ok');assert.equal(out.result.review.status,'advisory_verdict');assert.equal(out.result.review.calls,1);
  assert.equal(calls.length,3);assert.equal(out.planned.taskUnits,1);assert.equal(out.planned.review,'approved');
  const snap=await account.snapshot();assert.equal(snap.totalUsed,1);assert.equal(snap.advancedUsed,1);assert.equal(snap.reserved,0);
}));

test('the judge prompt is blinded: candidate texts with shuffled labels, never provider or model identities',()=>withAccount(async account=>{
  const {calls,fetcher}=fetcherLog();
  const out=await runCommercialTask({...base(account),input:{race:race2,review:localReview},raceOptions:{fetcher},judgeOptions:{fetcher}});
  const judgeBody=calls.find(c=>c.url.includes(':1234/')).body;
  assert.ok(!judgeBody.includes('alpha-local')&&!judgeBody.includes('beta-local')&&!judgeBody.includes('ollama'));
  assert.ok(judgeBody.includes('R1')&&judgeBody.includes('R2'));
  assert.deepEqual(out.result.review.identityMap.map(r=>r.model).sort(),['alpha-local','beta-local']);
}));

test('a denied review makes no judge call and still consumes one unit for the race only',()=>withAccount(async account=>{
  const {calls,fetcher}=fetcherLog();
  const out=await runCommercialTask({...base(account),input:{race:race2,review:{approved:false,judge:{provider:'lmstudio',model:'judge-local'}}},raceOptions:{fetcher},judgeOptions:{fetcher}});
  assert.equal(out.status,'completed');assert.deepEqual(out.result.review,{status:'denied',calls:0});assert.equal(calls.length,2);assert.equal(out.planned.judge,null);
  const snap=await account.snapshot();assert.equal(snap.totalUsed,1);assert.equal(snap.advancedUsed,1);
  const single=await runCommercialTask({...base(account,{taskId:'task-2'}),input:{race:{prompt:'q',targets:[{id:'a',provider:'ollama',model:'m'}],allowCloud:false}},raceOptions:{fetcher}});
  assert.equal(single.result.review.status,'not_requested');assert.equal(single.planned.advanced,false);
  const after=await account.snapshot();assert.equal(after.totalUsed,2);assert.equal(after.advancedUsed,1);
}));

test('the old two-step flow used two units; the unified task uses one for the same work',()=>withAccount(async account=>{
  const {fetcher}=fetcherLog();
  await runCommercialRace({...base(account,{taskId:'old-race'}),input:race2,raceOptions:{fetcher}});
  const combined={raceRequest:race2,judgeRequest:{prompt:race2.prompt,candidates:[{label:'R1',text:'42',provider:'ollama',model:'alpha-local'},{label:'R2',text:'42',provider:'ollama',model:'beta-local'}],judge:{provider:'lmstudio',model:'judge-local'},allowCloud:false,approveCandidateTransfer:true},limits:{maxCalls:3,maxCloudCalls:0,maxOutputTokens:4096,estimatedBudgetUsd:0}};
  await runCommercialCombined({...base(account,{taskId:'old-review'}),input:combined,combinedOptions:{fetcher}});
  assert.equal((await account.snapshot()).totalUsed,2);
  await runCommercialTask({...base(account,{taskId:'new-task'}),input:{race:race2,review:localReview},raceOptions:{fetcher},judgeOptions:{fetcher}});
  assert.equal((await account.snapshot()).totalUsed,3);
}));

test('a duplicate task ID after completion performs no provider call and consumes nothing',()=>withAccount(async account=>{
  const {calls,fetcher}=fetcherLog();
  await runCommercialTask({...base(account),input:{race:race2,review:localReview},raceOptions:{fetcher},judgeOptions:{fetcher}});
  const again=await runCommercialTask({...base(account),input:{race:race2,review:localReview},raceOptions:{fetcher},judgeOptions:{fetcher}});
  assert.equal(again.status,'already_committed');assert.equal(again.executed,false);assert.equal(calls.length,3);
  assert.equal((await account.snapshot()).totalUsed,1);
}));

test('concurrent submissions of the same task ID execute once',()=>withAccount(async account=>{
  let release;const gate=new Promise(r=>{release=r;});const calls=[];
  const fetcher=async url=>{calls.push(String(url));await gate;return String(url).includes(':1234/')?chat(verdict):ollama('42');};
  const first=runCommercialTask({...base(account),input:{race:race2,review:localReview},raceOptions:{fetcher},judgeOptions:{fetcher}});
  while(calls.length<2)await new Promise(r=>setTimeout(r,5));
  const second=await runCommercialTask({...base(account),input:{race:race2,review:localReview},raceOptions:{fetcher},judgeOptions:{fetcher}});
  release();const done=await first;
  assert.equal(second.status,'already_reserved');assert.equal(second.executed,false);assert.equal(done.status,'completed');assert.equal(calls.length,3);
  const snap=await account.snapshot();assert.equal(snap.totalUsed,1);assert.equal(snap.reserved,0);
}));

test('concurrent distinct tasks at the last advanced slot: exactly one runs',()=>withAccount(async account=>{
  for(let i=0;i<19;i++){await account.reserve('fill-'+i,{advanced:true});await account.commit('fill-'+i);}
  const {calls,fetcher}=fetcherLog();
  const results=await Promise.allSettled(['x-1','x-2'].map(taskId=>runCommercialTask({...base(account,{taskId}),input:{race:race2,review:localReview},raceOptions:{fetcher},judgeOptions:{fetcher}})));
  assert.equal(results.filter(r=>r.status==='fulfilled'&&r.value.status==='completed').length,1);
  assert.equal(results.filter(r=>r.status==='rejected'&&r.reason.code==='advanced_quota_exceeded').length,1);
  assert.equal(calls.length,3);assert.equal((await account.snapshot()).advancedUsed,20);
}));

test('a partial race failure skips the review and commits one unit; a total failure releases it',()=>withAccount(async account=>{
  const partial=async()=>assert.fail('judge must not run');
  let n=0;const oneFails=async url=>{if(String(url).includes(':1234/'))assert.fail('judge must not run');if(n++===0)throw new Error('provider down');return ollama('42');};
  const out=await runCommercialTask({...base(account),input:{race:race2,review:localReview},raceOptions:{fetcher:oneFails},judgeOptions:{fetcher:partial}});
  assert.equal(out.status,'completed');assert.equal(out.result.race.status,'partial');assert.equal(out.result.review.status,'skipped');assert.equal(out.result.review.reason,'insufficient_candidates');
  assert.equal((await account.snapshot()).totalUsed,1);
  const failed=await runCommercialTask({...base(account,{taskId:'task-fail'}),input:{race:race2,review:localReview},raceOptions:{fetcher:async()=>{throw new Error('down');}},judgeOptions:{fetcher:partial}});
  assert.equal(failed.status,'released');assert.equal(failed.result.race.status,'failed');
  const snap=await account.snapshot();assert.equal(snap.totalUsed,1);assert.equal(snap.reserved,0);
  const retry=await runCommercialTask({...base(account,{taskId:'task-fail'}),input:{race:race2,review:localReview},raceOptions:{fetcher:async()=>ollama('42')},judgeOptions:{fetcher:async()=>chat(verdict)}});
  assert.equal(retry.status,'completed');assert.equal((await account.snapshot()).totalUsed,2);
}));

test('a failing or abstaining judge is reported and never charges a second unit',()=>withAccount(async account=>{
  const fetcher=async url=>String(url).includes(':1234/')?(()=>{throw new Error('judge down');})():ollama('42');
  const out=await runCommercialTask({...base(account),input:{race:race2,review:localReview},raceOptions:{fetcher},judgeOptions:{fetcher}});
  assert.equal(out.status,'completed');assert.equal(out.result.review.status,'no_verdict');assert.equal(out.result.review.calls,1);
  const bad=async url=>String(url).includes(':1234/')?chat('not json'):ollama('42');
  const out2=await runCommercialTask({...base(account,{taskId:'task-2'}),input:{race:race2,review:localReview},raceOptions:{fetcher:bad},judgeOptions:{fetcher:bad}});
  assert.equal(out2.result.review.status,'no_verdict');
  const snap=await account.snapshot();assert.equal(snap.totalUsed,2);assert.equal(snap.advancedUsed,2);
}));

test('an interrupted task stays reserved until its lease expires, then recovers and runs once',async()=>{
  let clock=NOW;
  await withAccount(async(account,dir)=>{
    await account.reserve('crashed-1',{advanced:true});
    const {calls,fetcher}=fetcherLog();
    const blocked=await runCommercialTask({...base(account,{taskId:'crashed-1'}),input:{race:race2,review:localReview},raceOptions:{fetcher},judgeOptions:{fetcher}});
    assert.equal(blocked.status,'already_reserved');assert.equal(calls.length,0);
    clock+=120_000;
    const restarted=createUsageAccount({path:join(dir,'usage.json'),planId:'free',now:()=>clock,leaseMs:60000});
    const recovered=await restarted.recover();assert.equal(recovered.releasedReservations,1);
    const out=await runCommercialTask({...base(restarted,{taskId:'crashed-1'}),input:{race:race2,review:localReview},raceOptions:{fetcher},judgeOptions:{fetcher}});
    assert.equal(out.status,'completed');assert.equal(calls.length,3);
    const snap=await restarted.snapshot();assert.equal(snap.totalUsed,1);assert.equal(snap.reserved,0);
  },{now:()=>clock});
});

test('an executor exception releases the single reservation',()=>withAccount(async account=>{
  const fetcher=async()=>ollama('42');
  await assert.rejects(runCommercialTask({...base(account),input:{race:race2,review:localReview},raceOptions:{fetcher,signal:'not-a-signal'},judgeOptions:{fetcher}}),error=>error instanceof Error);
  const snap=await account.snapshot();assert.equal(snap.totalUsed,0);assert.equal(snap.reserved,0);
}));

test('unknown provider charges are refused before any reservation or call',()=>withAccount(async account=>{
  const fetcher=async()=>assert.fail('unexpected dispatch');
  const env={OPENAI_API_KEY:'fixture-openai-key',GROQ_API_KEY:'fixture-groq-key'};
  await assert.rejects(runCommercialTask({...base(account,{env}),input:{race:race2,review:{approved:true,judge:{provider:'groq',model:'j'},allowCloud:true}},raceOptions:{fetcher},judgeOptions:{fetcher}}),{code:'judge_cloud_approval_and_budget_required'});
  await assert.rejects(runCommercialTask({...base(account,{env}),input:{race:{prompt:'q',targets:[{id:'a',provider:'openai',model:'m'},{id:'b',provider:'ollama',model:'n'}],allowCloud:true}},raceOptions:{fetcher}}),{code:'missing_price_estimate'});
  const snap=await account.snapshot();assert.equal(snap.totalUsed,0);assert.equal(snap.reserved,0);
}));

test('the spend limit covers the race and the worst-case judge estimate together',()=>withAccount(async account=>{
  const rate={inputUsdPerMillion:1,outputUsdPerMillion:2};
  const env={OPENAI_API_KEY:'fixture-openai-key',GROQ_API_KEY:'fixture-groq-key'};
  const race={prompt:'q',targets:[{id:'a',provider:'openai',model:'m'},{id:'b',provider:'ollama',model:'n'}],allowCloud:true,rates:{a:rate}};
  const review={approved:true,judge:{provider:'groq',model:'j'},allowCloud:true,rate,estimatedBudgetUsd:1};
  const plan=commercialTaskPlan({race,review},env);
  assert.ok(plan.race.plannedEstimatedUsd<0.01&&plan.plannedEstimatedUsd>0.05);assert.equal(plan.judge.estimateBasis,'worst_case_candidate_length');
  const fetcher=async()=>assert.fail('unexpected dispatch');
  await assert.rejects(runCommercialTask({...base(account,{env,spendPolicy:{perTaskLimitUsd:0.01}}),input:{race,review},raceOptions:{fetcher},judgeOptions:{fetcher}}),{code:'spend_limit_exceeded'});
  // An explicit lower estimate can never lower the planned worst case below the limit.
  await assert.rejects(runCommercialTask({...base(account,{env,estimateUsd:0,spendPolicy:{perTaskLimitUsd:0.01}}),input:{race,review},raceOptions:{fetcher},judgeOptions:{fetcher}}),{code:'spend_limit_exceeded'});
  const snap=await account.snapshot();assert.equal(snap.reserved,0);assert.equal(snap.totalUsed,0);
}));

test('review contract violations are rejected before reservation',()=>withAccount(async account=>{
  const fetcher=async()=>assert.fail('unexpected dispatch');
  const run=input=>runCommercialTask({...base(account),input,raceOptions:{fetcher},judgeOptions:{fetcher}});
  await assert.rejects(run({race:{prompt:'q',targets:[{id:'a',provider:'ollama',model:'m'}],allowCloud:false},review:localReview}),{code:'review_requires_multiple_targets'});
  await assert.rejects(run({race:race2,review:{approved:true,judge:{provider:'ollama',model:'j'}}}),{code:'judge_provider_not_distinct'});
  await assert.rejects(run({race:race2,review:{approved:'yes',judge:{provider:'lmstudio',model:'j'}}}),{code:'invalid_review_request'});
  await assert.rejects(run({race:race2,review:{...localReview,endpoint:'https://x'}}),{code:'invalid_review_request'});
  await assert.rejects(run({race:race2,extra:1}),{code:'invalid_task_input'});
  // The race's privacy policy also binds the judge: local-only work cannot be reviewed by a cloud judge.
  await assert.rejects(runCommercialTask({...base(account,{env:{GROQ_API_KEY:'fixture-groq-key'}}),input:{race:{...race2,privacy:{mode:'local_only'}},review:{approved:true,judge:{provider:'groq',model:'j'},allowCloud:true,rate:{inputUsdPerMillion:1,outputUsdPerMillion:1},estimatedBudgetUsd:1}},raceOptions:{fetcher},judgeOptions:{fetcher}}),{code:'privacy_local_only_violation'});
  const snap=await account.snapshot();assert.equal(snap.reserved,0);assert.equal(snap.totalUsed,0);
}));

test('candidates the judge cannot accept are skipped without a call and the race still counts once',()=>withAccount(async account=>{
  const calls=[];const fetcher=async url=>{calls.push(String(url));return String(url).includes(':1234/')?chat(verdict):ollama('\u0001'.repeat(9000));};
  const out=await runCommercialTask({...base(account),input:{race:race2,review:localReview},raceOptions:{fetcher},judgeOptions:{fetcher}});
  assert.equal(out.status,'completed');assert.equal(out.result.review.status,'skipped');assert.equal(out.result.review.reason,'invalid_prompt');assert.equal(out.result.review.calls,0);assert.equal(calls.length,2);
  assert.equal((await account.snapshot()).totalUsed,1);
}));
