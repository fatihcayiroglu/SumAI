// RC87: privacy-aware admission across race, fallback, retry and judge paths; session stickiness.
import test from 'node:test';
import assert from 'node:assert/strict';
import {race,plan} from '../scripts/race.mjs';
import {judge,judgePlan} from '../scripts/judge.mjs';
import {combinedPlan} from '../scripts/combined.mjs';
import {validatePrivacyPolicy,admitTargets} from '../scripts/privacy-policy.mjs';
const NOW=Date.UTC(2026,11,17,12);
const now=()=>NOW;
const env={OPENAI_API_KEY:'fixture-openai-secret',GROQ_API_KEY:'fixture-groq-secret',ANTHROPIC_API_KEY:'fixture-anthropic-secret'};
const attest=(o={})=>({noTraining:true,zeroDataRetention:false,retentionDays:30,source:'data_processing_agreement',checkedAt:'2026-12-01',...o});
const targets=[{id:'a',provider:'openai',model:'fixture-a'},{id:'b',provider:'groq',model:'fixture-b'},{id:'l',provider:'ollama',model:'fixture-l'}];
const base=(more={})=>({prompt:'Return 42',targets,allowCloud:true,maxTokens:10,...more});
const chat=()=>Response.json({choices:[{message:{content:'42'},finish_reason:'stop'}],usage:{prompt_tokens:1,completion_tokens:1}});
const ollama=()=>Response.json({message:{content:'42'},done:true,done_reason:'stop'});
const counting=()=>{const calls=[];return {calls,fetcher:async url=>{calls.push(url);return url.includes('11434')?ollama():chat();}};};

test('local-only refuses any cloud target before a single request is sent',async()=>{
  const c=counting();
  await assert.rejects(race(base({privacy:{mode:'local_only'}}),{env,now,fetcher:c.fetcher}),{code:'privacy_local_only_violation',targetId:'a'});
  assert.equal(c.calls.length,0);
  const r=await race({prompt:'Return 42',targets:[targets[2]],privacy:{mode:'local_only'}},{env,now,fetcher:c.fetcher});
  assert.equal(r.privacy.mode,'local_only');assert.deepEqual(r.privacy.decisions.map(d=>d.basis),['loopback_local_endpoint']);
  assert.equal(c.calls.length,1);
});
test('an allowlist refuses a provider outside it in parallel, fallback and retry plans alike',async()=>{
  for(const extra of [{},{mode:'fallback'},{retry:{maxAttempts:2}}]){
    const c=counting();
    await assert.rejects(race(base({...extra,privacy:{mode:'allowlist',allowedProviders:['openai']}}),{env,now,fetcher:c.fetcher}),{code:'privacy_provider_not_allowed'});
    assert.throws(()=>plan(base({...extra,privacy:{mode:'allowlist',allowedProviders:['openai']}}),env),{code:'privacy_provider_not_allowed'});
    assert.equal(c.calls.length,0);
  }
});
test('data-handling requirements need a fresh operator attestation and never pass silently',()=>{
  const req={noTraining:true,maxRetentionDays:30};
  const t=[{id:'a',provider:'openai',model:'fixture-a'}];
  const p=privacy=>plan({prompt:'x',targets:t,allowCloud:true,privacy},env,{now});
  assert.throws(()=>p({mode:'allowlist',allowedProviders:['openai'],requirements:req}),{code:'privacy_unverified_provider'});
  assert.throws(()=>p({mode:'allowlist',allowedProviders:['openai'],requirements:req,attestations:{openai:attest({checkedAt:'2026-01-01'})}}),{code:'privacy_attestation_stale'});
  assert.throws(()=>p({mode:'allowlist',allowedProviders:['openai'],requirements:req,attestations:{openai:attest({checkedAt:'2026-12-30'})}}),{code:'privacy_attestation_stale'});
  assert.throws(()=>p({mode:'allowlist',allowedProviders:['openai'],requirements:req,attestations:{openai:attest({retentionDays:null})}}),e=>e.code==='privacy_requirement_not_met'&&e.unmet.includes('maxRetentionDays'));
  assert.throws(()=>p({mode:'allowlist',allowedProviders:['openai'],requirements:req,attestations:{openai:attest({noTraining:false})}}),e=>e.unmet.includes('noTraining'));
  assert.throws(()=>p({mode:'allowlist',allowedProviders:['openai'],requirements:{zeroDataRetention:true},attestations:{openai:attest()}}),{code:'privacy_requirement_not_met'});
  const ok=p({mode:'allowlist',allowedProviders:['openai'],requirements:req,attestations:{openai:attest({reference:'DPA v3 section 4'})}});
  assert.equal(ok.privacy.decisions[0].basis,'operator_attested');assert.equal(ok.privacy.decisions[0].dataHandling.source,'data_processing_agreement');
  assert.match(ok.privacy.disclaimer,/cannot independently verify/);
  // Allowlisted without requirements: admitted, but explicitly reported as not attested.
  const bare=p({mode:'allowlist',allowedProviders:['openai']});
  assert.equal(bare.privacy.decisions[0].dataHandling,'not_attested');
});
test('privacy policy shapes are strict',()=>{
  for(const bad of [{mode:'everything'},{mode:'local_only',allowedProviders:['openai']},{mode:'allowlist'},{mode:'allowlist',allowedProviders:['agensi']},{mode:'allowlist',allowedProviders:['openai'],attestations:{groq:attest()}},{mode:'allowlist',allowedProviders:['openai'],attestations:{openai:attest({source:'blog'})}},{mode:'allowlist',allowedProviders:['openai'],attestations:{openai:attest({checkedAt:'2026-02-30'})}},{mode:'allowlist',allowedProviders:['openai'],attestations:{openai:attest({zeroDataRetention:true,retentionDays:30})}},{mode:'allowlist',allowedProviders:['openai'],requirements:{noTraining:false}},{mode:'allowlist',allowedProviders:['openai'],extra:1},{mode:'local_only',attestations:{ollama:attest()}}])
    assert.throws(()=>validatePrivacyPolicy(bad),{code:'invalid_privacy_policy'},JSON.stringify(bad));
  assert.throws(()=>admitTargets(validatePrivacyPolicy({mode:'local_only'}),[],-1),{code:'invalid_time'});
});
test('the judge call is admitted under the same privacy rules',async()=>{
  const review={prompt:'Question',candidates:[{label:'R1',text:'One',provider:'ollama',model:'a'},{label:'R2',text:'Two',provider:'vllm',model:'b'}],judge:{provider:'openai',model:'judge-model'},approveCandidateTransfer:true,allowCloud:true,estimatedBudgetUsd:1,rate:{inputUsdPerMillion:1,outputUsdPerMillion:1}};
  let calls=0;
  await assert.rejects(judge({...review,privacy:{mode:'local_only'}},{env,fetcher:async()=>{calls++;return chat();}}),{code:'privacy_local_only_violation'});
  assert.equal(calls,0);
  assert.equal(judgePlan({...review,privacy:{mode:'allowlist',allowedProviders:['openai']}},env).privacy.mode,'allowlist');
  const local={...review,judge:{provider:'ollama',model:'judge-local'},candidates:[{label:'R1',text:'One',provider:'openai',model:'a'},{label:'R2',text:'Two',provider:'groq',model:'b'}]};
  delete local.allowCloud;delete local.estimatedBudgetUsd;delete local.rate;
  assert.equal(judgePlan({...local,privacy:{mode:'local_only'}},env).privacy.decisions[0].basis,'loopback_local_endpoint');
});
test('a combined plan requires the judge to share the race privacy policy',()=>{
  const raceRequest={prompt:'Q',targets:[{id:'a',provider:'ollama',model:'m1'},{id:'b',provider:'vllm',model:'m2'}],privacy:{mode:'local_only'}};
  const judgeRequest={prompt:'Q',candidates:[{label:'R1',text:'x',provider:'ollama',model:'m1'},{label:'R2',text:'y',provider:'vllm',model:'m2'}],judge:{provider:'lmstudio',model:'j'},approveCandidateTransfer:true};
  const limits={maxCalls:3,maxCloudCalls:0,maxOutputTokens:4096,estimatedBudgetUsd:0};
  assert.throws(()=>combinedPlan({raceRequest,judgeRequest,limits},env),{code:'combined_privacy_mismatch'});
  assert.equal(combinedPlan({raceRequest,judgeRequest:{...judgeRequest,privacy:{mode:'local_only'}},limits},env).status,'combined_planned');
});
test('session stickiness keeps the previous target first without bypassing filters',async()=>{
  const t=[{id:'a',provider:'openai',model:'fixture-a'},{id:'b',provider:'groq',model:'fixture-b'}];
  const p=routing=>plan({prompt:'x',targets:t,allowCloud:true,mode:'fallback',routing},env);
  const kept=p({session:{previousTargetId:'b'}});
  assert.deepEqual(kept.targets.map(x=>x.targetId),['b','a']);assert.deepEqual(kept.session,{previousTargetId:'b',kept:true,reason:'promoted_previous_target',cacheContinuity:'same_target_first'});
  assert.equal(p({policy:'given-order',session:{previousTargetId:'a'}}).session.reason,'already_first');
  // A target removed by capability requirements is not brought back by the session.
  const gone=plan({prompt:'x',targets:[{id:'a',provider:'openai',model:'m'},{id:'l',provider:'llamacpp',model:'m'}],allowCloud:true,mode:'fallback',routing:{requirements:{tools:true},session:{previousTargetId:'l'}}},env);
  assert.deepEqual(gone.targets.map(x=>x.targetId),['a']);assert.equal(gone.session.kept,false);assert.equal(gone.session.cacheContinuity,'switched');
  for(const bad of [{previousTargetId:'B!'},{previousTargetId:'a',extra:1},'a'])assert.throws(()=>p({session:bad}),{code:'invalid_routing'});
  // Fallback actually dispatches to the previous target first.
  const seen=[];
  const r=await race({prompt:'Return 42',targets:t,allowCloud:true,maxTokens:10,mode:'fallback',routing:{session:{previousTargetId:'b'}}},{env,fetcher:async url=>{seen.push(url);return chat();}});
  assert.equal(seen.length,1);assert.match(seen[0],/groq/);assert.equal(r.session.kept,true);
});
