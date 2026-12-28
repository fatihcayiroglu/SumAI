import test from 'node:test';
import assert from 'node:assert/strict';
import {plan,race} from '../scripts/race.mjs';

const targets=[
  {id:'high',provider:'openai',model:'high-fixture'},
  {id:'cheap',provider:'groq',model:'cheap-fixture'},
  {id:'local',provider:'ollama',model:'local-fixture'},
  {id:'unknown',provider:'lmstudio',model:'unknown-fixture'}
];
const env={OPENAI_API_KEY:'fixture-openai-secret',GROQ_API_KEY:'fixture-groq-secret'};
const row=(target,correct,missing=0)=>({provider:target.provider,model:target.model,correct,
  incorrect:20-correct-missing,incomplete:0,error:0,notCalled:0,missing});
const rates={high:{inputUsdPerMillion:10,outputUsdPerMillion:10},cheap:{inputUsdPerMillion:1,outputUsdPerMillion:1}};
function request({routing={},...rest}={}){
  return {prompt:'Return 42',targets,allowCloud:true,maxTokens:20,mode:'fallback',rates,
    routing:{policy:'accuracy-cost',task:'math',minAccuracyPercent:80,
      accuracyProfile:{schemaVersion:1,task:'math',caseCount:20,models:[row(targets[0],19),row(targets[1],16),row(targets[2],14)]},...routing},...rest};
}
const ids=p=>p.targets.map(t=>t.targetId);
const chat=()=>Response.json({choices:[{message:{content:'42'},finish_reason:'stop'}],usage:{prompt_tokens:1,completion_tokens:1}});
const local=()=>Response.json({message:{content:'42'},done:true,done_reason:'stop'});
test('accuracy-cost prefers the cheaper model meeting the explicit threshold over higher accuracy and cheaper weak local',()=>{
  const p=plan(request(),env);
  assert.deepEqual(ids(p),['cheap','high','local','unknown']);
  assert.deepEqual(p.routing.decision.targets.map(x=>x.status),['meets_threshold','meets_threshold','below_threshold','insufficient_evidence']);
  assert.equal(p.routing.decision.thresholdMet,true);
  assert.equal(p.routing.decision.caseCount,20);
  assert.equal(p.routing.decision.targets[0].correct,16);
  assert.equal(p.plannedCloudCalls,2);
  assert.ok(!JSON.stringify(p).includes(env.GROQ_API_KEY));
  assert.ok(!JSON.stringify(p).includes('Return 42'));
});
test('fallback dispatch matches its plan and does not call the more expensive target on success',async()=>{
  const supplied=request(),calls=[];
  const r=await race(supplied,{env,fetcher:async url=>{calls.push(url);return chat();}});
  assert.deepEqual(r.routing.decision,plan(supplied,env).routing.decision);
  assert.equal(calls.length,1);
  assert.match(calls[0],/groq/);
  assert.equal(r.provisionalTargetId,'cheap');
  assert.equal(r.budget.attemptedCloudCalls,1);
});
test('approved fallback continues to the next ranked target after a failed request',async()=>{
  const calls=[];
  const r=await race(request(),{env,fetcher:async url=>{calls.push(url);return calls.length===1?new Response('',{status:503}):chat();}});
  assert.equal(calls.length,2);
  assert.match(calls[0],/groq/); assert.match(calls[1],/openai/);
  assert.equal(r.provisionalTargetId,'high');
});
test('when no model qualifies, prefer observed accuracy and report the unmet threshold',()=>{
  const p=plan(request({routing:{minAccuracyPercent:100}}),env);
  assert.deepEqual(ids(p),['high','cheap','local','unknown']);
  assert.equal(p.routing.decision.thresholdMet,false);
});
test('missing cases remain in the denominator and insufficient samples do not qualify',()=>{
  const models=[row(targets[0],16,4),row(targets[1],9,11),row(targets[2],15)];
  const p=plan(request({routing:{accuracyProfile:{schemaVersion:1,task:'math',caseCount:20,models}}}),env);
  assert.deepEqual(ids(p),['high','local','cheap','unknown']);
  assert.equal(p.routing.decision.targets[0].status,'meets_threshold');
  assert.equal(p.routing.decision.targets[2].status,'insufficient_evidence');
  assert.equal(p.routing.decision.targets[2].attempted,9);
});
test('unknown estimates are not zero and rank after known qualified estimates',()=>{
  const p=plan(request({rates:{high:rates.high}}),env);
  assert.deepEqual(ids(p),['high','cheap','local','unknown']);
  assert.equal(p.routing.decision.targets[1].priceKnown,false);
  assert.equal(p.plannedEstimatedUsd,null);
});
test('equally priced qualified models use accuracy and exact ties preserve order',()=>{
  const p=plan(request({rates:{high:rates.high,cheap:rates.high}}),env);
  assert.deepEqual(ids(p),['high','cheap','local','unknown']);
  const models=[row(targets[0],16),row(targets[1],16)];
  const t=plan(request({rates:{high:rates.high,cheap:rates.high},routing:{accuracyProfile:{schemaVersion:1,task:'math',caseCount:20,models}}}),env);
  assert.deepEqual(ids(t),['high','cheap','local','unknown']);
});
test('a sufficiently accurate local model has zero estimated cloud cost and can be first',async()=>{
  const models=[row(targets[0],19),row(targets[1],16),row(targets[2],17)];
  const supplied=request({routing:{accuracyProfile:{schemaVersion:1,task:'math',caseCount:20,models}}});
  assert.equal(ids(plan(supplied,env))[0],'local');
  let n=0;
  const r=await race(supplied,{env,fetcher:async url=>{n++;assert.match(url,/127\.0\.0\.1/);return local();}});
  assert.equal(n,1);assert.equal(r.budget.attemptedCloudCalls,0);
});
test('excluded capability targets cannot reappear even if their profile is valid',()=>{
  const t=[...targets.slice(0,2),{id:'local',provider:'llamacpp',model:'local-fixture'}];
  const models=[row(t[0],19),row(t[1],16),row(t[2],20)];
  const p=plan(request({targets:t,routing:{requirements:{tools:true},accuracyProfile:{schemaVersion:1,task:'math',caseCount:20,models}}}),env);
  assert.ok(!ids(p).includes('local'));assert.ok(p.routing.decision.targets.every(x=>x.targetId!=='local'));
});
test('invalid thresholds, mixed ranking options and session override are rejected before any call',async()=>{
  let calls=0;
  for(const routing of [{minAccuracyPercent:0},{minAccuracyPercent:101},{minAccuracyPercent:'80'},{minAccuracyPercent:80.5},{minAccuracyPercent:undefined},{history:[]},{capabilities:{high:['math']}},{session:{previousTargetId:'local'}},{policy:'lowest-estimate'},{task:'general'}]){
    await assert.rejects(race(request({routing}),{env,fetcher:async()=>{calls++;return chat();}}),/invalid_(routing|accuracy_profile)/);
  }
  assert.equal(calls,0);
});
test('the full approved budget, call count, and privacy checks remain binding',async()=>{
  let calls=0;
  for(const extra of [{allowCloud:false},{maxCloudCalls:1},{maxTotalCalls:3},{estimatedBudgetUsd:0},{privacy:{mode:'local_only'}}]){
    await assert.rejects(race(request(extra),{env,fetcher:async()=>{calls++;return chat();}}));
  }
  assert.equal(calls,0);
});
test('parallel mode still calls all approved targets and does not use ranking as an answer quality score',async()=>{
  let calls=0;
  const r=await race(request({mode:'parallel'}),{env,fetcher:async url=>{
    calls++;return url.includes('11434')?local():chat();
  }});
  assert.equal(calls,4);
  assert.match(r.selectionPolicy,/not a quality or truth score/);
  assert.deepEqual(r.routing.orderedTargetIds,['cheap','high','local','unknown']);
});
