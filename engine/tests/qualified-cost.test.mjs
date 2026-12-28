import test from 'node:test';
import assert from 'node:assert/strict';
import {plan,race} from '../scripts/race.mjs';
import {recoveryAdvice} from '../scripts/recovery-advice.mjs';

const day='2026-12-28',now=()=>Date.parse(day+'T12:00:00Z');
const a={id:'a',provider:'openai',model:'alpha'},b={id:'b',provider:'groq',model:'beta'},c={id:'c',provider:'ollama',model:'gamma'};
const env={OPENAI_API_KEY:'fixture-openai-secret',GROQ_API_KEY:'fixture-groq-secret'};
const rate=x=>({inputUsdPerMillion:x,outputUsdPerMillion:x});
const label=(t,correct=100)=>({provider:t.provider,model:t.model,correct,incorrect:100-correct,incomplete:0,error:0,notCalled:0,missing:0});
const metric=(t,outcome='complete',latencyMs=100)=>({provider:t.provider,model:t.model,outcome,latencyMs:['uncertain','skipped'].includes(outcome)?null:latencyMs});
function fixture(targets=[a,b,c]){
  const policy={asOf:day,recentDays:3,baselineDays:5,minSamples:10,preferredCompletionPercent:70,completionDropPoints:10,latencyIncreasePercent:50,minLatencyIncreaseMs:50};
  const profile={schemaVersion:1,task:'math',caseCount:100,models:targets.map(t=>label(t))};
  const runs=['2026-12-24',day].flatMap((d,j)=>Array.from({length:100},(_,i)=>({runId:'r'+j+'-'+i,observedOn:d,results:targets.map(t=>metric(t))})));
  return {prompt:'Private arithmetic: 6*7',targets,mode:'fallback',allowCloud:true,maxTokens:32,check:{kind:'number',expected:42},
    rates:Object.fromEntries(targets.filter(t=>t.provider!=='ollama').map(t=>[t.id,rate(t.id==='a'?2:1)])),routing:{
      policy:'qualified-cost',task:'math',difficulty:'simple',minSamples:10,minAccuracyPercent:80,maxEvidenceAgeDays:7,evidenceAsOf:day,
      evidenceTimeline:{schemaVersion:1,task:'math',batches:[{difficulty:'simple',evaluatedOn:day,profile}]},
      performanceEvidence:{schemaVersion:1,task:'math',runs},performancePolicy:policy,qualification:{maxP95LatencyMs:250,maxTargets:2}
    }};
}
const labels=q=>q.routing.evidenceTimeline.batches[0].profile.models;
const runs=q=>q.routing.performanceEvidence.runs;
const dec=q=>plan(q,env,{now}).routing.decision;
const row=(q,id)=>dec(q).targets.find(t=>t.targetId===id);
const allowed=q=>dec(q).qualification.permittedTargetIds;
const reject=(q,code)=>assert.throws(()=>dec(q),{code});
const modify=(q,t,recent,fn)=>runs(q).filter(r=>(r.observedOn===day)===recent).forEach((r,i)=>{const j=r.results.findIndex(m=>m.provider===t.provider&&m.model===t.model);r.results[j]=fn(i);});
const chat=(text='42')=>Response.json({choices:[{message:{content:text},finish_reason:'stop'}]});
const local=(text='42')=>Response.json({message:{content:text},done:true,done_reason:'stop'});

test('qualified cost prefers local then cheaper cloud, while reserving full pool',()=>{
  const q=fixture(),p=plan(q,env,{now});
  assert.deepEqual(p.targets.map(t=>t.targetId),['c','b','a']);
  assert.deepEqual(allowed(q),['c','b']);
  assert.equal(p.plannedCloudCalls,2);assert.equal(p.limits.reservedOutputTokens,96);
  assert.equal(dec(q).qualification.fullApprovedPoolReserved,true);
  assert.equal(row(q,'a').qualified,true);assert.equal(row(q,'a').permitted,false);
  assert.ok(!JSON.stringify(p).includes(q.prompt)&&!JSON.stringify(p).includes(env.OPENAI_API_KEY));
});
test('price tie uses accuracy, then completion, then p95, then original order',()=>{
  const q=fixture([a,b]);q.rates.a=rate(1);
  assert.deepEqual(allowed(q),['a','b']);
  labels(q)[0]=label(a,95);assert.deepEqual(allowed(q),['b','a']);
  labels(q)[0]=label(a);modify(q,a,true,i=>metric(a,i<3?'error':'complete'));assert.deepEqual(allowed(q),['b','a']);
  modify(q,a,true,()=>metric(a,'complete',110));assert.deepEqual(allowed(q),['b','a']);
});
test('exact decimal ordering does not collapse small positive estimate into zero',()=>{
  const q=fixture([a,b]);q.rates.a=rate(1e-20);q.rates.b=rate(0);
  assert.deepEqual(allowed(q),['b','a']);
});
test('unknown price never qualifies, even when evidence is perfect',()=>{
  const q=fixture();delete q.rates.b;
  assert.deepEqual(allowed(q),['c','a']);assert.deepEqual(row(q,'b').reasons,['unknown_price']);
  q.estimatedBudgetUsd=1;reject(q,'missing_price_estimate');
});
test('accuracy uses lower Wilson bound rather than raw observed percentage',()=>{
  const q=fixture();labels(q)[2]=label(c,85);
  assert.deepEqual(allowed(q),['b','a']);assert.deepEqual(row(q,'c').reasons,['accuracy_below_threshold']);
});
test('missing accuracy outcomes and absent model do not qualify',()=>{
  const q=fixture();labels(q)[1]={...label(b,0),incorrect:0,missing:100};labels(q).pop();
  assert.deepEqual(allowed(q),['a']);assert.deepEqual(row(q,'b').reasons,['insufficient_accuracy']);assert.deepEqual(row(q,'c').reasons,['insufficient_accuracy']);
});
test('accuracy freshness and difficulty never borrow stale or different tier',()=>{
  const q=fixture();q.routing.evidenceTimeline.batches[0].evaluatedOn='2026-12-01';reject(q,'fresh_evidence_required');
  q.routing.evidenceTimeline.batches[0].evaluatedOn=day;q.routing.difficulty='complex';reject(q,'fresh_evidence_required');
});
test('both UTC pins must match host clock',()=>{
  const q=fixture();q.routing.evidenceAsOf='2026-12-27';reject(q,'evidence_day_changed');
  q.routing.evidenceAsOf=day;q.routing.performancePolicy.asOf='2026-12-27';reject(q,'performance_day_changed');
  delete q.routing.evidenceAsOf;reject(q,'invalid_routing');
});
test('unused future or invalid accuracy batch is still rejected',()=>{
  const q=fixture();const unused=structuredClone(q.routing.evidenceTimeline.batches[0]);unused.difficulty='complex';unused.evaluatedOn='2026-12-29';
  q.routing.evidenceTimeline.batches.push(unused);reject(q,'future_evidence');
  unused.evaluatedOn=day;unused.profile.models[0].correct=101;reject(q,'invalid_accuracy_profile');
});
test('future or duplicate operational run is rejected even with ample valid samples',()=>{
  const q=fixture();runs(q).push(structuredClone(runs(q)[0]));reject(q,'invalid_performance_evidence');
  runs(q).at(-1).runId='future';runs(q).at(-1).observedOn='2026-12-29';reject(q,'future_performance_evidence');
});
test('recent completion uses lower bound, not raw completion fraction',()=>{
  const q=fixture();modify(q,c,true,i=>metric(c,i<25?'error':'complete'));
  assert.ok(row(q,'c').reasons.includes('completion_below_threshold'));
  assert.deepEqual(allowed(q),['b','a']);
});
test('skipped or missing recent attempts cannot count as evidence',()=>{
  const q=fixture();modify(q,c,true,i=>metric(c,i<9?'complete':'skipped'));
  assert.ok(row(q,'c').reasons.includes('insufficient_recent'));assert.deepEqual(allowed(q),['b','a']);
});
test('no baseline cannot be treated as no deterioration',()=>{
  const q=fixture();modify(q,c,false,()=>metric(c,'skipped'));
  assert.deepEqual(row(q,'c').reasons,['insufficient_baseline','latency_comparison_unavailable']);assert.deepEqual(allowed(q),['b','a']);
});
test('uncertain latency in either window cannot qualify',()=>{
  for(const recent of [true,false]){
    const q=fixture();modify(q,c,recent,i=>metric(c,i===0?'uncertain':'complete'));
    assert.deepEqual(row(q,'c').reasons,['latency_comparison_unavailable']);assert.deepEqual(allowed(q),['b','a']);
  }
});
test('absolute p95 bound applies even with stable high latency',()=>{
  const q=fixture();for(const recent of [true,false])modify(q,c,recent,()=>metric(c,'complete',251));
  assert.deepEqual(row(q,'c').reasons,['latency_above_limit']);
  for(const recent of [true,false])modify(q,c,recent,()=>metric(c,'complete',250));
  assert.equal(row(q,'c').qualified,true);
});
test('latency deterioration disqualifies despite passing absolute limit',()=>{
  const q=fixture();modify(q,c,true,()=>metric(c,'complete',150));
  assert.deepEqual(row(q,'c').reasons,['latency_increase']);assert.deepEqual(allowed(q),['b','a']);
});
test('completion deterioration disqualifies despite passing lower bound',()=>{
  const q=fixture();modify(q,c,true,i=>metric(c,i<15?'error':'complete'));
  assert.deepEqual(row(q,'c').reasons,['completion_drop']);assert.deepEqual(allowed(q),['b','a']);
});
test('no qualifying provider fails closed before dispatch',async()=>{
  const q=fixture();q.routing.minAccuracyPercent=100;
  await assert.rejects(race(q,{env,now,fetcher:()=>assert.fail('dispatch')}),{code:'no_qualified_provider'});
});
test('failed qualified calls never dispatch capped or unqualified fallback',async()=>{
  const q=fixture();q.routing.qualification.maxTargets=1;labels(q)[1]=label(b,60);
  const calls=[];const r=await race(q,{env,now,fetcher:async url=>{calls.push(url);return local('41');}});
  assert.equal(calls.length,1);assert.equal(r.provisionalTargetId,null);
  assert.equal(r.results.find(t=>t.targetId==='b').reason,'cascade_not_permitted');assert.equal(r.results.find(t=>t.targetId==='a').reason,'cascade_not_permitted');
});
test('reference mismatch advances to next qualified model only',async()=>{
  const q=fixture();let calls=0;
  const r=await race(q,{env,now,fetcher:async()=>++calls===1?local('41'):chat()});
  assert.equal(calls,2);assert.equal(r.provisionalTargetId,'b');assert.equal(r.results.find(t=>t.targetId==='a').reason,'cascade_not_permitted');assert.deepEqual(r.routing.decision,dec(q));
});
test('complete reference match stops before remaining qualified target',async()=>{
  const q=fixture();let calls=0;
  const r=await race(q,{env,now,fetcher:async()=>{calls++;return local();}});
  assert.equal(calls,1);assert.equal(r.results.find(t=>t.targetId==='b').reason,'fallback_complete');
});
test('qualification does not reduce prior cloud, output, call or monetary reservation',()=>{
  for(const [field,value] of [['maxCloudCalls',1],['maxTotalCalls',1],['maxTotalOutputTokens',32],['estimatedBudgetUsd',0]]){
    const q=fixture();q.routing.qualification.maxTargets=1;q[field]=value;assert.throws(()=>dec(q));
  }
});
test('cloud consent and local-only privacy cannot be bypassed by qualification',()=>{
  const q=fixture();q.allowCloud=false;reject(q,'cloud_consent_required');q.allowCloud=true;q.privacy={mode:'local_only'};reject(q,'privacy_local_only_violation');
});
test('parallel, retries, automatic difficulty and sticky session are refused',()=>{
  const q=fixture();q.mode='parallel';reject(q,'invalid_qualification');q.mode='fallback';
  q.retry={maxAttempts:2};q.maxCloudCalls=4;reject(q,'invalid_qualification');delete q.retry;
  q.routing.difficulty='auto';reject(q,'invalid_routing');q.routing.difficulty='simple';
  q.routing.session={previousTargetId:'a'};reject(q,'invalid_routing');
});
test('static profiles, competing policy fields and missing qualification are rejected',()=>{
  for(const field of ['history','accuracyProfile','difficultyProfiles','cascade']){
    const q=fixture();q.routing[field]={};reject(q,'invalid_routing');
  }
  const q=fixture();delete q.routing.qualification;reject(q,'invalid_qualification');
  const other=fixture();other.routing.policy='recent-performance';reject(other,'invalid_routing');
});
test('qualification schema rejects out of range, fractional or undeclared keys',()=>{
  for(const [k,v] of [['maxTargets',0],['maxTargets',7],['maxP95LatencyMs',0],['maxP95LatencyMs',1.5],['maxP95LatencyMs',3600001],['extra',true]]){
    const q=fixture();q.routing.qualification[k]=v;reject(q,'invalid_qualification');
  }
});
test('capability-filtered pool cannot hide malformed supplied evidence',()=>{
  const q=fixture();q.routing.requirements={reasoning:true};
  const d=dec(q);assert.deepEqual(d.targets.map(t=>t.targetId),['a']);
  labels(q)[2].correct=101;reject(q,'invalid_accuracy_profile');
  labels(q)[2].correct=100;runs(q)[0].results[2].latencyMs=-1;reject(q,'invalid_performance_evidence');
});
test('recovery advice cannot weaken qualification or substitute another policy',async()=>{
  const q=fixture([c]);const report=await race(q,{env,now,fetcher:async()=>local('40')});
  function next(){return fixture([b]);}
  const alternatives=[{id:'valid',request:next()}];
  for(const [id,change] of [
    ['looser_latency',r=>r.routing.qualification.maxP95LatencyMs++],
    ['more_targets',r=>r.routing.qualification.maxTargets++],
    ['looser_completion',r=>r.routing.performancePolicy.preferredCompletionPercent--],
    ['different_window',r=>r.routing.performancePolicy.baselineDays++],
    ['looser_accuracy',r=>r.routing.minAccuracyPercent--],
    ['older_accuracy',r=>r.routing.maxEvidenceAgeDays++],
    ['other_policy',r=>r.routing={policy:'lowest-estimate'}]
  ]){const request=next();change(request);alternatives.push({id,request});}
  // The advisory accepts at most six alternatives per input.
  for(const alternative of alternatives){
    const out=recoveryAdvice({originalRequest:q,originalPlannedAtMs:now(),report,alternatives:[alternative],
      limits:{maxCalls:6,maxCloudCalls:6,maxOutputTokens:1000,estimatedBudgetUsd:1},history:[],minSamples:10,ranking:'cost_first'},env,{now});
    assert.equal(out.recommendedAlternativeId,alternative.id==='valid'?'valid':null,alternative.id);
    if(alternative.id!=='valid')assert.equal(out.alternatives[0].reason,'task_or_policy_changed',alternative.id);
  }
});
