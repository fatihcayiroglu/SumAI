import test from 'node:test';
import assert from 'node:assert/strict';
import {plan,race} from '../scripts/race.mjs';
import {buildDifficultyProfiles,wilsonInterval95} from '../scripts/accuracy-profile.mjs';

const targets=[
  {id:'premium',provider:'openai',model:'fixture-high'},
  {id:'budget',provider:'groq',model:'fixture-cheap'},
  {id:'local',provider:'ollama',model:'fixture-local'},
  {id:'unmeasured',provider:'lmstudio',model:'fixture-new'}
];
const env={OPENAI_API_KEY:'fixture-openai-secret',GROQ_API_KEY:'fixture-groq-secret'};
const rates={premium:{inputUsdPerMillion:10,outputUsdPerMillion:10},budget:{inputUsdPerMillion:1,outputUsdPerMillion:1}};
const profile=(correct,n=100)=>({schemaVersion:1,task:'math',caseCount:n,models:correct.map((c,i)=>({provider:targets[i].provider,model:targets[i].model,correct:c,incorrect:n-c,incomplete:0,error:0,notCalled:0,missing:0}))});
const request=(routing={},rest={})=>({prompt:'Return 42',targets,allowCloud:true,rates,maxTokens:32,mode:'fallback',routing:{
  policy:'difficulty-adaptive',task:'math',difficulty:'simple',minAccuracyPercent:80,
  difficultyProfiles:{simple:profile([98,95,88]),standard:profile([95,89,80]),complex:profile([96,75,65])},...routing},...rest});
const ids=p=>p.targets.map(t=>t.targetId);
const chat=()=>Response.json({choices:[{message:{content:'42'},finish_reason:'stop'}],usage:{prompt_tokens:1,completion_tokens:1}});
const local=()=>Response.json({message:{content:'42'},done:true,done_reason:'stop'});
const evaluation=(prompt='Simple 42')=>({targets:targets.slice(0,2),cases:[{id:'q',prompt,reference:{kind:'number',expected:42}}],runs:[{caseId:'q',report:{results:targets.slice(0,2).map(t=>({targetId:t.id,provider:t.provider,model:t.model,status:'ok',finish:'stop',text:'42'})),provisionalTargetId:'premium'}}]});
test('changing the selected difficulty changes the order, not the approved target set or reservation',()=>{
  const s=plan(request(),env),m=plan(request({difficulty:'standard'}),env),c=plan(request({difficulty:'complex'}),env);
  assert.deepEqual(ids(s),['local','budget','premium','unmeasured']);
  assert.deepEqual(ids(m),['budget','premium','local','unmeasured']);
  assert.deepEqual(ids(c),['premium','budget','local','unmeasured']);
  for(const p of [s,m,c]){
    assert.equal(p.plannedCloudCalls,2);assert.equal(p.plannedEstimatedUsd,s.plannedEstimatedUsd);
    assert.equal(p.routing.decision.thresholdBasis,'descriptive_wilson_lower_95');
    assert.equal(p.routing.decision.difficultySource,'caller_selected');
    assert.equal(p.routing.decision.thresholdMet,true);
  }
  assert.equal(c.routing.decision.difficulty,'complex');
});
test('a perfect small sample does not masquerade as a strong lower confidence bound',()=>{
  const p=plan(request({difficultyProfiles:{simple:profile([10,10,10],10)}}),env);
  assert.equal(p.routing.decision.thresholdMet,false);
  assert.ok(p.routing.decision.targets.slice(0,3).every(t=>t.status==='below_threshold'&&t.observedAccuracyInterval95.lower<0.8));
  assert.equal(p.routing.decision.targets[3].observedAccuracyInterval95,null);
});
test('Wilson bounds are finite ordered, monotonic, and have exact endpoints',()=>{
  for(let n=1;n<=200;n++){
    let prev=-1;
    for(let c=0;c<=n;c++){
      const {lower,upper}=wilsonInterval95(c,n);
      assert.ok(lower>=0&&lower<=c/n+1e-14&&upper<=1&&upper>=c/n-1e-14&&lower>=prev);
      prev=lower;
    }
    assert.equal(wilsonInterval95(0,n).lower,0);
    assert.equal(wilsonInterval95(n,n).upper,1);
  }
});
test('missing and failed cases still count against the difficulty-specific denominator',()=>{
  const p=profile([90,90,90]);
  p.models[0].incorrect=0;p.models[0].missing=10;
  p.models[1].incorrect=0;p.models[1].error=10;
  const out=plan(request({difficultyProfiles:{simple:p}}),env).routing.decision;
  assert.equal(out.caseCount,100);
  const a=out.targets.find(t=>t.targetId==='premium'),b=out.targets.find(t=>t.targetId==='budget');
  assert.equal(a.attempted,90);assert.equal(b.attempted,100);
  assert.deepEqual(a.observedAccuracyInterval95,b.observedAccuracyInterval95);
});
test('insufficient attempted samples are last, even when all attempted responses were correct',()=>{
  const p=profile([9,75,65]);p.models[0].incorrect=0;p.models[0].missing=91;
  const out=plan(request({difficultyProfiles:{simple:p}}),env);
  assert.deepEqual(ids(out),['budget','local','premium','unmeasured']);
  assert.equal(out.routing.decision.targets[2].status,'insufficient_evidence');
});
test('a missing selected stratum refuses rather than using easier labels',async()=>{
  let calls=0;
  await assert.rejects(race(request({difficulty:'complex',difficultyProfiles:{simple:profile([100,100,100])}}),{env,fetcher:async()=>{calls++;return chat();}}),/invalid_routing/);
  assert.equal(calls,0);
});
test('every supplied stratum is validated, including unused ones and unknown tiers',()=>{
  const bad=profile([100,90,80]);bad.models[0].incorrect=1;
  for(const p of [{simple:profile([98,95,88]),complex:bad},{simple:profile([98,95,88]),extreme:profile([100,100,100])}]){
    assert.throws(()=>plan(request({difficultyProfiles:p}),env),/invalid_(routing|accuracy_profile)/);
  }
});
test('difficulty and threshold reject invalid or ambiguous inputs before dispatch',async()=>{
  for(const r of [{difficulty:'auto'},{difficulty:undefined},{minAccuracyPercent:0},{minAccuracyPercent:101},{minAccuracyPercent:80.1},{minSamples:9},{accuracyProfile:profile([99,98,97])},{history:[]},{capabilities:{budget:['math']}},{session:{previousTargetId:'budget'}},{policy:'given-order'},{task:'code'}]){
    await assert.rejects(race(request(r),{env,fetcher:async()=>assert.fail('must not dispatch')}),/invalid_(routing|accuracy_profile)/);
  }
});
test('no profile accessor is invoked during planning',()=>{
  const r=request();let access=0;Object.defineProperty(r.routing.difficultyProfiles,'complex',{enumerable:true,get(){access++;return profile([100,100,100]);}});
  assert.throws(()=>plan(r,env),/invalid_routing/);assert.equal(access,0);
});
test('unknown cloud cost stays unknown and sorts after known qualifying prices',()=>{
  const p=plan(request({minAccuracyPercent:70},{rates:{premium:rates.premium}}),env);
  assert.deepEqual(ids(p),['local','premium','budget','unmeasured']);
  assert.equal(p.routing.decision.targets.find(t=>t.targetId==='budget').priceKnown,false);
  assert.equal(p.plannedEstimatedUsd,null);
});
test('capability filters cannot be overridden by difficulty evidence',()=>{
  const t=targets.map(x=>x.id==='local'?{...x,provider:'llamacpp'}:x);
  const p=profile([98,95,100]);p.models[2].provider='llamacpp';
  const out=plan(request({requirements:{tools:true},difficultyProfiles:{simple:p}},{targets:t}),env);
  assert.ok(!ids(out).includes('local'));assert.ok(out.routing.decision.targets.every(t=>t.targetId!=='local'));
});
test('fallback calls only the first successful chosen model and transfers no profile',async()=>{
  const r=request({difficulty:'standard'}),calls=[];
  const out=await race(r,{env,fetcher:async(url,options)=>{calls.push({url,body:JSON.parse(options.body)});return chat();}});
  assert.equal(out.provisionalTargetId,'budget');assert.equal(calls.length,1);assert.match(calls[0].url,/groq/);
  const sent=JSON.stringify(calls[0].body);
  assert.ok(!sent.includes('difficultyProfiles')&&!sent.includes('correct')&&!sent.includes('fixture-high'));
  assert.deepEqual(out.routing.decision,plan(r,env).routing.decision);
});
test('a failed first model still uses explicitly approved fallback and unchanged reference gate',async()=>{
  const r=request({difficulty:'complex'},{check:{kind:'exact-text',accepted:['42']}}),calls=[];
  const out=await race(r,{env,fetcher:async url=>{calls.push(url);return calls.length===1?Response.json({choices:[{message:{content:'41'},finish_reason:'stop'}]}):chat();}});
  assert.equal(calls.length,2);assert.match(calls[0],/openai/);assert.match(calls[1],/groq/);
  assert.equal(out.provisionalTargetId,'budget');
});
test('privacy, full worst-case budget and call limits are not bypassed by cheaper routing',async()=>{
  for(const extra of [{allowCloud:false},{estimatedBudgetUsd:0},{maxCloudCalls:1},{maxTotalCalls:3},{privacy:{mode:'local_only'}}]){
    await assert.rejects(race(request({},extra),{env,fetcher:async()=>assert.fail('must not dispatch')}));
  }
});
test('parallel keeps all approved models and does not promote rank into a truth claim',async()=>{
  let calls=0;
  const out=await race(request({difficulty:'complex'},{mode:'parallel'}),{env,fetcher:async url=>{calls++;return url.includes('11434')?local():chat();}});
  assert.equal(calls,4);assert.match(out.selectionPolicy,/not a quality or truth score/);
});
test('builder returns only separate numeric profiles, no prompt or reference contents',()=>{
  const out=buildDifficultyProfiles({task:'math',evaluations:{simple:evaluation('Private simple question'),complex:evaluation('Private hard question')}},env);
  assert.deepEqual(Object.keys(out.difficultyProfiles),['simple','complex']);
  assert.equal(out.difficultyProfiles.simple.models[0].correct,1);
  assert.ok(!JSON.stringify(out).includes('Private')&&!JSON.stringify(out).includes('expected'));
});
test('builder refuses normalized duplicates both across and within difficulty buckets',()=>{
  const a=evaluation('  Café 42 '),b=evaluation('Cafe\u0301   42');
  assert.throws(()=>buildDifficultyProfiles({task:'math',evaluations:{simple:a,complex:b}},env),/invalid_accuracy_profile/);
  a.cases.push({...b.cases[0],id:'q2'});
  assert.throws(()=>buildDifficultyProfiles({task:'math',evaluations:{simple:a}},env),/invalid_accuracy_profile/);
});
test('builder rejects invalid tier, missing data and extra fields',()=>{
  for(const x of [{task:'math',evaluations:{}},{task:'math',evaluations:{auto:evaluation()}},{task:'math',evaluations:[]},{task:'math',evaluations:{simple:evaluation()},guess:true}]){
    assert.throws(()=>buildDifficultyProfiles(x,env),/invalid_accuracy_profile/);
  }
});
