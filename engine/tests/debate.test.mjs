import test from 'node:test';
import assert from 'node:assert/strict';
import {debatePlan,debate,debateSynthesisPlan,debateSynthesis} from '../scripts/debate.mjs';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {generateKeyPairSync} from 'node:crypto';
import {mkdtemp,rm} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {signEntitlement} from '../scripts/license.mjs';
import {createUsageAccount} from '../scripts/usage-accounting.mjs';
import {runCommercialDebate,runCommercialDebateSynthesis} from '../scripts/task-orchestrator.mjs';
const env={GROQ_API_KEY:'fixture-groq-key',MISTRAL_API_KEY:'fixture-mistral-key',OPENAI_API_KEY:'fixture-openai-key'};
const candidates=[{label:'R1',provider:'openai',model:'candidate-one',text:'The first independent answer is 42.'},{label:'R2',provider:'anthropic',model:'candidate-two',text:'The second independent answer is 41.'}];
const rate={inputUsdPerMillion:10,outputUsdPerMillion:10};
const reviewers=[{id:'local-a',provider:'ollama',model:'review-a'},{id:'local-b',provider:'lmstudio',model:'review-b'},{id:'cloud-c',provider:'groq',model:'review-c',rate}];
const base=(extra={})=>({prompt:'Which answer is right?',candidates,reviewers,approveCandidateTransfer:true,allowCloud:true,maxTokens:32,
  limits:{maxCalls:3,maxCloudCalls:1,maxOutputTokens:96,estimatedBudgetUsd:1},...extra});
const review=(preferredLabel='R1',rationale='The first answer is better supported.',synthesis='42')=>({preferredLabel,rationale,synthesis});
function reply(url,v=review()){
  const content=typeof v==='string'?v:JSON.stringify(v);
  return url.includes('11434')?Response.json({message:{content},done:true,done_reason:'stop',prompt_eval_count:20,eval_count:10}):
    Response.json({choices:[{message:{content},finish_reason:'stop'}],usage:{prompt_tokens:20,completion_tokens:10}});
}
const synthesis=(extra={})=>({prompt:'Which answer is right?',reviews:[
  {label:'R1',provider:'ollama',model:'review-a',rationale:'Reason one.',synthesis:'42'},
  {label:'R2',provider:'lmstudio',model:'review-b',rationale:'Reason two.',synthesis:'41'}],
  judge:{provider:'vllm',model:'final-local'},approveReviewTransfer:true,allowCloud:false,maxTokens:32,...extra});

test('debate plan reserves every review, shows blinded labels, and contains no answer or key',()=>{
  const p=debatePlan(base(),env);
  assert.equal(p.status,'debate_planned');
  assert.deepEqual(p.reservation,{calls:3,cloudCalls:1,outputTokens:96,estimatedUsd:p.reviewers[2].estimatedUsd});
  assert.deepEqual(p.candidateLabels,['R1','R2']);
  assert.ok(p.reservation.estimatedUsd>0);
  for(const text of [base().prompt,candidates[0].text,env.GROQ_API_KEY])assert.ok(!JSON.stringify(p).includes(text));
});
test('three reviewers receive the same blinded prompt and dissent is preserved',async()=>{
  const calls=[];
  const r=await debate(base(),{env,fetcher:async(url,options)=>{
    calls.push(JSON.parse(options.body).messages[0].content);
    return reply(url,review(calls.length===3?'R2':'R1'));
  }});
  assert.equal(calls.length,3);assert.ok(calls.every(c=>c===calls[0]));
  assert.ok(calls[0].includes(candidates[0].text));
  for(const c of candidates){assert.ok(!calls[0].includes(c.model));assert.ok(!calls[0].includes('"provider"'));}
  assert.equal(r.status,'debate_complete');
  assert.equal(r.agreement.status,'majority');
  assert.deepEqual(r.agreement.dissent,[{judgeId:'cloud-c',preferredLabel:'R2'}]);
  assert.equal(r.finalSynthesis,'not_run_requires_separate_approval');
  assert.equal(r.budget.attemptedCloudCalls,1);
});
test('two conflicting reviewers report a split, not a winner',async()=>{
  let calls=0;
  const r=await debate(base({reviewers:reviewers.slice(0,2)}),{env,fetcher:async url=>reply(url,review(++calls===1?'R1':'R2'))});
  assert.equal(r.agreement.status,'split');
  assert.deepEqual(r.agreement.leadingLabels,['R1','R2']);
});
test('all reviewers may abstain; agreement is not truth',async()=>{
  const r=await debate(base(),{env,fetcher:async url=>reply(url,review(null))});
  assert.equal(r.status,'debate_complete');assert.equal(r.agreement.status,'all_abstained');
  assert.deepEqual(r.agreement.leadingLabels,[]);
  assert.match(r.disclaimer,/not independent verification/);
});
test('failed response does not count as an abstention or a valid vote and is never retried',async()=>{
  let calls=0;
  const r=await debate(base(),{env,fetcher:async url=>++calls===2?new Response('',{status:503}):reply(url)});
  assert.equal(calls,3);assert.equal(r.status,'partial_debate');assert.deepEqual(r.coverage,{planned:3,valid:2,invalidOrNotCalled:1});
  assert.equal(r.agreement.judges,2);assert.equal(r.agreementScope,'valid_advisory_verdicts_only');
  assert.equal(r.agreement.abstentions,0);
});
test('one valid review is not represented as consensus',async()=>{
  let calls=0;
  const r=await debate(base(),{env,fetcher:async url=>++calls===1?reply(url):reply(url,'{"preferredLabel":"R99","rationale":"bad","synthesis":"bad"}')});
  assert.equal(r.status,'partial_debate');assert.equal(r.agreement,null);
  assert.equal(r.coverage.valid,1);
});
test('all malformed review verdicts produce no verdict, without further calls',async()=>{
  let calls=0;
  const r=await debate(base(),{env,fetcher:async url=>{calls++;return reply(url,'not json');}});
  assert.equal(r.status,'no_verdict');assert.equal(r.agreement,null);assert.equal(calls,3);
});
test('full aggregate cloud estimate is checked before any review is dispatched',async()=>{
  const rs=[{id:'a',provider:'groq',model:'a',rate},{id:'b',provider:'mistral',model:'b',rate}];
  const input=base({reviewers:rs,limits:{maxCalls:2,maxCloudCalls:2,maxOutputTokens:64,estimatedBudgetUsd:1}});
  const p=debatePlan(input,env);
  input.limits.estimatedBudgetUsd=p.reviewers[0].estimatedUsd*1.5;
  let calls=0;
  await assert.rejects(debate(input,{env,fetcher:async()=>{calls++;throw Error('not expected');}}),{code:'debate_budget_exceeded'});
  assert.equal(calls,0);
});
test('review call, cloud call, token and consent limits fail closed',async()=>{
  let calls=0;
  for(const input of [base({approveCandidateTransfer:false}),base({allowCloud:false}),base({limits:{...base().limits,maxCalls:2}}),base({limits:{...base().limits,maxCloudCalls:0}}),base({limits:{...base().limits,maxOutputTokens:95}})]){
    await assert.rejects(debate(input,{env,fetcher:async()=>{calls++;throw Error('not expected');}}));
  }
  assert.equal(calls,0);
});
test('privacy is checked against every reviewer before even the first local dispatch',async()=>{
  let calls=0;
  const input=base({privacy:{mode:'local_only'}});
  await assert.rejects(debate(input,{env,fetcher:async()=>{calls++;throw Error('not expected');}}),{code:'privacy_local_only_violation'});
  assert.equal(calls,0);
});
test('reviewer identifiers and providers must be distinct, including from candidate providers',()=>{
  for(const rs of [[reviewers[0],{...reviewers[1],id:reviewers[0].id}],[reviewers[0],{...reviewers[0],id:'other',model:'other'}],[reviewers[0],{id:'bad',provider:'openai',model:'j',rate}],[reviewers[0],{...reviewers[1],rate}]]){
    assert.throws(()=>debatePlan(base({reviewers:rs}),env));
  }
});
test('malformed or secret-containing inputs fail without accessing getters',()=>{
  let touched=0;
  const bad={get reviewers(){touched++;return reviewers;}};
  assert.throws(()=>debatePlan({...base(),reviewers:Object.defineProperty([],0,{get(){touched++;return reviewers[0];},enumerable:true})},env));
  assert.throws(()=>debatePlan(bad,env));assert.equal(touched,0);
  assert.throws(()=>debatePlan(base({reviewers:[{...reviewers[0],id:env.GROQ_API_KEY},reviewers[1]]}),env),{code:'credential_in_input'});
});
test('input snapshot prevents mutation between approved review calls',async()=>{
  const input=structuredClone(base()),prompts=[];
  const r=await debate(input,{env,fetcher:async(url,options)=>{
    prompts.push(JSON.parse(options.body).messages[0].content);
    input.candidates[0].text='UNAPPROVED replacement';input.reviewers[1].model='unapproved-model';
    return reply(url);
  }});
  assert.equal(r.status,'debate_complete');assert.equal(prompts.length,3);
  assert.ok(prompts.every(p=>!p.includes('UNAPPROVED replacement')));
  assert.equal(r.reviews[1].model,'review-b');
});
test('synthesis is separately authorized and uses only chosen review texts',async()=>{
  const input=synthesis(),p=debateSynthesisPlan(input,env);let calls=0;
  assert.equal(p.scope,'separately_approved_debate_synthesis');
  assert.equal(p.labelMeaning,'reviewer_response_not_original_candidate');
  const r=await debateSynthesis(input,{env,fetcher:async(url,options)=>{
    calls++;
    const prompt=JSON.parse(options.body).messages[0].content;
    const data=JSON.parse(prompt.slice(prompt.indexOf('\nDATA:\n')+7));
    assert.deepEqual(JSON.parse(data.candidates[0].text),{rationale:'Reason one.',synthesis:'42'});
    assert.equal(data.candidates.length,2);assert.ok(!prompt.includes('review-a'));
    return reply(url);
  }});
  assert.equal(calls,1);assert.equal(r.status,'advisory_verdict');assert.equal(r.labelMeaning,p.labelMeaning);
});
test('synthesis cannot be authorized by the earlier candidate-transfer flag, and cannot reuse a reviewer provider',async()=>{
  let calls=0;
  for(const input of [synthesis({approveReviewTransfer:false}),synthesis({approveReviewTransfer:undefined,approveCandidateTransfer:true}),synthesis({judge:{provider:'ollama',model:'different'}}),synthesis({privacy:{mode:'local_only'},judge:{provider:'groq',model:'final'},allowCloud:true,rate,estimatedBudgetUsd:1})]){
    await assert.rejects(debateSynthesis(input,{env,fetcher:async()=>{calls++;throw Error('not expected');}}));
  }
  assert.equal(calls,0);
});
test('review output containing configured credential is not accepted or transferred',async()=>{
  const r=await debate(base(),{env,fetcher:async url=>reply(url,review('R1',env.GROQ_API_KEY))});
  assert.equal(r.status,'no_verdict');assert.ok(!JSON.stringify(r).includes(env.GROQ_API_KEY));
  const input=synthesis();input.reviews[0].rationale=env.GROQ_API_KEY;
  assert.throws(()=>debateSynthesisPlan(input,env),{code:'credential_in_input'});
});
test('strict CLI has a network-free plan and refuses duplicate JSON keys',()=>{
  const file=fileURLToPath(new URL('../scripts/debate.mjs',import.meta.url));
  const local=base({reviewers:reviewers.slice(0,2),allowCloud:false});
  const p=spawnSync(process.execPath,[file,'--plan'],{input:JSON.stringify(local),encoding:'utf8',timeout:5000});
  assert.equal(p.status,0,p.stdout);assert.equal(JSON.parse(p.stdout).status,'debate_planned');
  const bad=spawnSync(process.execPath,[file,'--plan'],{input:'{"prompt":"x","prompt":"y"}',encoding:'utf8',timeout:5000});
  assert.equal(bad.status,1);assert.equal(JSON.parse(bad.stdout).error,'invalid_json_input');
});

const {publicKey,privateKey}=generateKeyPairSync('ed25519');
const NOW=1_800_000_000_000;
const envelope=signEntitlement({schemaVersion:1,licenseId:'lic-debate',plan:'free',issuedAt:NOW-1000,expiresAt:NOW+86_400_000,keyId:'k1',deviceId:null},privateKey,'k1');
async function withAccount(fn){
  const dir=await mkdtemp(join(tmpdir(),'sumai-debate-'));
  try{
    const account=createUsageAccount({path:join(dir,'usage.json'),planId:'free',now:()=>NOW,leaseMs:60000});
    return await fn({account,taskId:'review-stage',envelope,licenseOptions:{publicKeys:{k1:publicKey},nowMs:NOW,graceMs:0},env:{},spendPolicy:{perTaskLimitUsd:1,dailyLimitUsd:5,monthlyLimitUsd:20}});
  }finally{await rm(dir,{recursive:true,force:true});}
}
const localInput=()=>base({reviewers:reviewers.slice(0,2),allowCloud:false});
test('commercial debate consumes one advanced unit for multiple reviews and prevents duplicate dispatch',()=>withAccount(async opts=>{
  let calls=0;
  const args={...opts,input:localInput(),debateOptions:{fetcher:async url=>{calls++;return reply(url);}}};
  const first=await runCommercialDebate(args);
  assert.equal(first.status,'completed');assert.equal(calls,2);
  const again=await runCommercialDebate(args);assert.equal(again.status,'already_committed');assert.equal(calls,2);
  const snap=await opts.account.snapshot();assert.equal(snap.totalUsed,1);assert.equal(snap.advancedUsed,1);assert.equal(snap.reserved,0);
}));
test('commercial debate with no valid reviews releases quota; provider costs may still occur',()=>withAccount(async opts=>{
  const result=await runCommercialDebate({...opts,input:localInput(),debateOptions:{fetcher:async url=>reply(url,'invalid')}});
  assert.equal(result.status,'released');assert.equal(result.result.status,'no_verdict');
  const snap=await opts.account.snapshot();assert.equal(snap.totalUsed,0);assert.equal(snap.reserved,0);
}));
test('commercial debate refuses spend or quota before reviewer dispatch',()=>withAccount(async opts=>{
  let calls=0;const fetcher=async()=>{calls++;throw Error('unexpected');};
  await assert.rejects(runCommercialDebate({...opts,env,input:base(),spendPolicy:{perTaskLimitUsd:0},debateOptions:{fetcher}}),{code:'spend_limit_exceeded'});
  for(let i=0;i<20;i++){await opts.account.reserve('fill-'+i,{advanced:true});await opts.account.commit('fill-'+i);}
  await assert.rejects(runCommercialDebate({...opts,input:localInput(),debateOptions:{fetcher}}),{code:'advanced_quota_exceeded'});
  assert.equal(calls,0);
}));
test('commercial synthesis requires its own separately approved task and does not replay review calls',()=>withAccount(async opts=>{
  let calls=0;const debateOptions={fetcher:async url=>{calls++;return reply(url);}};
  await runCommercialDebate({...opts,input:localInput(),debateOptions});
  await assert.rejects(runCommercialDebateSynthesis({...opts,taskId:'final-stage',input:synthesis({approveReviewTransfer:false}),debateOptions}),{code:'review_transfer_approval_required'});
  const r=await runCommercialDebateSynthesis({...opts,taskId:'final-stage',input:synthesis(),debateOptions});
  assert.equal(r.status,'completed');assert.equal(calls,3);assert.equal((await opts.account.snapshot()).advancedUsed,2);
}));
