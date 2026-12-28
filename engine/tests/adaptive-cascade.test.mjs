import test from 'node:test';
import assert from 'node:assert/strict';
import {plan,race,resultExitCode} from '../scripts/race.mjs';
import {classifyDifficulty} from '../scripts/route.mjs';

const targets=[
  {id:'premium',provider:'openai',model:'fixture-high'},
  {id:'budget',provider:'groq',model:'fixture-cheap'},
  {id:'local',provider:'ollama',model:'fixture-local'},
  {id:'unknown',provider:'lmstudio',model:'fixture-new'}
];
const env={OPENAI_API_KEY:'fixture-openai-secret',GROQ_API_KEY:'fixture-groq-secret'};
const rates={premium:{inputUsdPerMillion:10,outputUsdPerMillion:10},budget:{inputUsdPerMillion:1,outputUsdPerMillion:1}};
const profile=(correct,task='math',n=100)=>({schemaVersion:1,task,caseCount:n,models:correct.map((c,i)=>({provider:targets[i].provider,model:targets[i].model,correct:c,incorrect:n-c,incomplete:0,error:0,notCalled:0,missing:0}))});
const profiles=task=>({simple:profile([98,95,88],task),standard:profile([95,89,30],task),complex:profile([96,75,20],task)});
function request(routing={},extra={}){
  return {prompt:'6*7',targets,allowCloud:true,rates,maxTokens:32,mode:'fallback',check:{kind:'number',expected:42},routing:{
    policy:'adaptive-cascade',task:'math',difficulty:'auto',minAccuracyPercent:80,difficultyProfiles:profiles('math'),cascade:{acceptance:'reference',maxTargets:2},...routing},...extra};
}
const ids=p=>p.targets.map(t=>t.targetId);
const chat=(text='42',finish='stop')=>Response.json({choices:[{message:{content:text},finish_reason:finish}],usage:{prompt_tokens:1,completion_tokens:1}});
const local=(text='42',finish='stop')=>Response.json({message:{content:text},done:true,done_reason:finish});
test('local heuristic selects a simple bucket only for narrow short arithmetic',()=>{
  for(const s of ['6*7',' 1 + 2 = ','999-2?'])assert.equal(classifyDifficulty(s,'math').difficulty,'simple');
  for(const s of ['Explain this theorem','6*7 and prove a lemma','6/7','x+y','1+2\n3+4','42','9999+1'])assert.notEqual(classifyDifficulty(s,'math').difficulty,'simple');
  assert.equal(classifyDifficulty('6*7','general').difficulty,'standard');
});
test('heuristic is conservative for technical tasks, long input, many lines and fences',()=>{
  for(const [p,t] of [['x','code'],['x','analysis'],['a'.repeat(1501),'general'],['text\n'.repeat(12),'writing'],['before ``` code','general'],['~~~ example','writing']]){
    const d=classifyDifficulty(p,t);assert.equal(d.difficulty,'complex');assert.ok(d.signals.length);
  }
  assert.equal(classifyDifficulty('Kısa açıklama yap','writing').difficulty,'standard');
});
test('automatic classification routes into the selected bucket and does not expose prompt text',()=>{
  const p=plan(request({}, {prompt:'A private question about arithmetic'}),env);
  const d=p.routing.decision;
  assert.equal(d.difficulty,'standard');assert.equal(d.difficultySource,'local_shape_heuristic_v1');
  assert.equal(d.targets.find(t=>t.targetId==='local').correct,30);
  assert.ok(!JSON.stringify(p).includes('A private question')&&!JSON.stringify(p).includes(env.GROQ_API_KEY));
});
test('explicit difficulty overrides the heuristic without inferring signals',()=>{
  const p=plan(request({difficulty:'complex'}),env);
  assert.equal(p.routing.decision.difficulty,'complex');assert.equal(p.routing.decision.difficultySource,'caller_selected');
  assert.equal(Object.hasOwn(p.routing.decision,'difficultySignals'),false);
});
test('missing automatically selected bucket fails before dispatch, never substitutes simpler evidence',async()=>{
  await assert.rejects(race(request({difficultyProfiles:{simple:profile([98,95,88])}},{prompt:'explain the theorem'}),{env,fetcher:()=>assert.fail('dispatch')}),/invalid_routing/);
});
test('all unused profiles are validated before auto routing',()=>{
  const bad=profiles('math');bad.complex.models[0].incorrect=99;
  assert.throws(()=>plan(request({difficultyProfiles:bad}),env),/invalid_accuracy_profile/);
});
test('reference cascade probes measured cheapest and then orders strongest remaining evidence',()=>{
  const p=plan(request({difficulty:'complex'}),env);
  assert.deepEqual(ids(p),['local','premium','budget','unknown']);
  assert.deepEqual(p.routing.decision.cascade.permittedTargetIds,['local','premium']);
  assert.equal(p.routing.decision.cascade.maxProviderCalls,2);
  assert.equal(p.routing.decision.cascade.fullApprovedPoolReserved,true);
  assert.equal(p.plannedCloudCalls,2);assert.equal(p.limits.reservedOutputTokens,128);
  assert.equal(p.routing.decision.targets[0].status,'below_threshold');
});
test('cheap complete reference match stops the cascade with zero cloud dispatch',async()=>{
  const q=request({difficulty:'complex'}),calls=[];
  const r=await race(q,{env,fetcher:async(url,o)=>{calls.push(url);assert.ok(!JSON.stringify(JSON.parse(o.body)).includes('difficultyProfiles'));return local();}});
  assert.equal(calls.length,1);assert.equal(r.provisionalTargetId,'local');assert.equal(r.budget.attemptedCloudCalls,0);
  assert.equal(r.results.find(t=>t.targetId==='premium').reason,'fallback_complete');
  assert.equal(r.results.find(t=>t.targetId==='budget').reason,'cascade_not_permitted');
  assert.deepEqual(r.routing.decision,plan(q,env).routing.decision);
});
test('a wrong cheap response escalates to strongest remaining measured model, not cheapest next',async()=>{
  const calls=[];
  const r=await race(request({difficulty:'complex'}),{env,fetcher:async u=>{calls.push(u);return calls.length===1?local('41'):chat();}});
  assert.equal(calls.length,2);assert.match(calls[0],/11434/);assert.match(calls[1],/openai/);
  assert.equal(r.provisionalTargetId,'premium');assert.equal(r.results[0].verification.passed,false);
  assert.equal(r.budget.attemptedCloudCalls,1);
});
test('a complete but wrong reference never becomes a provisional result at cap',async()=>{
  let calls=0;
  const r=await race(request({cascade:{acceptance:'reference',maxTargets:1}}),{env,fetcher:async()=>{calls++;return local('41');}});
  assert.equal(calls,1);assert.equal(r.provisionalTargetId,null);assert.equal(resultExitCode(r),2);
  assert.equal(r.verificationStatus,'no_complete_verified_candidate');
});
test('a truncated reference match cannot stop escalation',async()=>{
  let calls=0;
  const r=await race(request(),{env,fetcher:async()=>++calls===1?local('42','length'):chat()});
  assert.equal(calls,2);assert.equal(r.provisionalTargetId,'premium');
});
test('transport failure advances only within the permitted sequence',async()=>{
  let calls=0;
  const r=await race(request(),{env,fetcher:async()=>++calls===1?new Response('',{status:503}):chat()});
  assert.equal(calls,2);assert.equal(r.provisionalTargetId,'premium');
});
test('pre-aborted and mid-cascade cancellation never dispatch later models',async()=>{
  const before=new AbortController();before.abort();
  const r=await race(request(),{env,signal:before.signal,fetcher:()=>assert.fail('late dispatch')});
  assert.equal(r.provisionalTargetId,null);
  const mid=new AbortController();let n=0;
  const m=await race(request(),{env,signal:mid.signal,fetcher:async()=>{n++;mid.abort();return local('41');}});
  assert.equal(n,1);assert.equal(m.provisionalTargetId,null);
});
test('qualified-only mode skips weak and unsampled models and still reserves approved pool',async()=>{
  const q=request({difficulty:'complex',cascade:{acceptance:'qualified',maxTargets:6}},{check:undefined});
  const p=plan(q,env);assert.deepEqual(p.routing.decision.cascade.permittedTargetIds,['premium']);
  let calls=0;
  const r=await race(q,{env,fetcher:async u=>{calls++;assert.match(u,/openai/);return chat();}});
  assert.equal(calls,1);assert.equal(r.provisionalTargetId,'premium');
  assert.equal(r.verificationStatus,'not_requested');assert.match(r.selectionPolicy,/not a quality or truth score/);
  assert.equal(p.plannedCloudCalls,2);
});
test('qualified-only mode fails closed if no model meets the evidence threshold',async()=>{
  await assert.rejects(race(request({minAccuracyPercent:100,cascade:{acceptance:'qualified',maxTargets:2}},{check:undefined}),{env,fetcher:()=>assert.fail('dispatch')}),/no_qualified_provider/);
});
test('qualified-only mode respects optional structural validation and skips remaining weak models',async()=>{
  const q=request({difficulty:'standard',cascade:{acceptance:'qualified',maxTargets:3}},{check:{kind:'json'}});
  let calls=0;
  const r=await race(q,{env,fetcher:async()=>++calls===1?chat('not JSON'):chat('{"answer":42}')});
  assert.equal(calls,2);assert.equal(r.provisionalTargetId,'premium');
  assert.ok(r.results.filter(x=>x.status==='not_called').every(x=>x.reason==='cascade_not_permitted'));
});
test('reference cascade refuses absent or syntax-only checks and accepts exact text',()=>{
  for(const check of [undefined,{kind:'json'},{kind:'javascript-script-syntax'}])
    assert.throws(()=>plan(request({}, {check}),env),/cascade_reference_required/);
  assert.equal(plan(request({}, {check:{kind:'exact-text',accepted:['42']}}),env).routing.decision.cascade.acceptance,'reference');
});
test('invalid limits, retry, parallel, mixed legacy policy and getters fail before calls',()=>{
  for(const route of [{cascade:{acceptance:'reference',maxTargets:0}},{cascade:{acceptance:'reference',maxTargets:7}},{cascade:{acceptance:'guess',maxTargets:2}},{cascade:{acceptance:'reference',maxTargets:2,extra:true}},{cascade:undefined},{session:{previousTargetId:'local'}},{history:[]},{accuracyProfile:profile([99,99,99])},{policy:'difficulty-adaptive'},{difficulty:'unknown'}])
    assert.throws(()=>plan(request(route),env),/invalid_(routing|cascade)/);
  assert.throws(()=>plan(request({}, {mode:'parallel'}),env),/invalid_cascade/);
  const q=request();let n=0;Object.defineProperty(q.routing.cascade,'maxTargets',{enumerable:true,get(){n++;return 2;}});
  assert.throws(()=>plan(q,env),/invalid_routing/);assert.equal(n,0);
});
test('ordinary valid retry options are refused for the hard cascade call count',async()=>{
  const q=request({difficulty:'simple',difficultyProfiles:{simple:profile([98,95])}},{targets:targets.slice(0,2),retry:{maxAttempts:2},maxCloudCalls:4});
  await assert.rejects(race(q,{env,fetcher:()=>assert.fail('dispatch')}),/invalid_cascade/);
});
test('all caps bound actual dispatch even if every model returns a wrong complete answer',async()=>{
  for(let cap=1;cap<=6;cap++){
    let n=0;
    const q=request({cascade:{acceptance:'reference',maxTargets:cap}});
    const r=await race(q,{env,fetcher:async u=>{n++;return u.includes('11434')?local('41'):chat('41');}});
    assert.equal(n,Math.min(cap,targets.length));assert.equal(r.provisionalTargetId,null);
    assert.equal(r.routing.decision.cascade.maxProviderCalls,n);
  }
});
test('full approved pool is checked for cloud consent, privacy, call, output and spend limits before routing',async()=>{
  for(const extra of [{allowCloud:false},{privacy:{mode:'local_only'}},{maxCloudCalls:1},{maxTotalCalls:3},{maxTotalOutputTokens:100},{estimatedBudgetUsd:0}]){
    await assert.rejects(race(request({cascade:{acceptance:'reference',maxTargets:1}},extra),{env,fetcher:()=>assert.fail('dispatch')}));
  }
});
test('capabilities filter the cheapest possible probe before a cascade is scheduled',()=>{
  const t=targets.map(x=>x.id==='local'?{...x,provider:'llamacpp'}:x),p=profile([98,95,100]);p.models[2].provider='llamacpp';
  const out=plan(request({difficulty:'simple',difficultyProfiles:{simple:p},requirements:{tools:true}},{targets:t}),env);
  assert.equal(ids(out)[0],'budget');assert.ok(!ids(out).includes('local'));
});
test('unknown prices are not free and unknown evidence is not treated as stronger',()=>{
  const q=request({difficulty:'complex'},{rates:{budget:rates.budget}});
  const p=plan(q,env);
  assert.equal(p.plannedEstimatedUsd,null);assert.equal(p.routing.decision.targets.find(t=>t.targetId==='premium').priceKnown,false);
  assert.equal(ids(p).at(-1),'unknown');
});
test('with no sampled target reference mode can still verify a bounded probe without claiming measured strength',()=>{
  const q=request({difficulty:'simple',difficultyProfiles:{simple:profile([1,1,1],'math',1)}});
  const p=plan(q,env);assert.ok(p.routing.decision.targets.every(t=>t.status==='insufficient_evidence'));
  assert.equal(p.routing.decision.thresholdMet,false);assert.equal(ids(p)[0],'local');
});
