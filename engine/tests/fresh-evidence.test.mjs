import test from 'node:test';
import assert from 'node:assert/strict';
import {buildEvidenceTimeline,freshEvidence} from '../scripts/accuracy-profile.mjs';
import {plan,race} from '../scripts/race.mjs';

const now=()=>Date.parse('2026-12-27T23:59:59.999Z');
const DAY=86400000;
const targets=[
  {id:'premium',provider:'openai',model:'fixture-high'},
  {id:'budget',provider:'groq',model:'fixture-cheap'},
  {id:'local',provider:'ollama',model:'fixture-local'},
  {id:'unmeasured',provider:'lmstudio',model:'fixture-new'}
];
const configs=targets.map(t=>({targetId:t.id,id:t.provider,model:t.model}));
const env={OPENAI_API_KEY:'fixture-openai-secret',GROQ_API_KEY:'fixture-groq-secret'};
const rates={premium:{inputUsdPerMillion:10,outputUsdPerMillion:10},budget:{inputUsdPerMillion:1,outputUsdPerMillion:1}};
const modelRow=(i,c,n)=>({provider:targets[i].provider,model:targets[i].model,correct:c,incorrect:n-c,incomplete:0,error:0,notCalled:0,missing:0});
const profile=(values,n=100,task='math')=>({schemaVersion:1,task,caseCount:n,models:values.map((c,i)=>modelRow(i,c,n))});
const batch=(evaluatedOn,values,n=100,difficulty='simple')=>({difficulty,evaluatedOn,profile:profile(values,n)});
const timeline=(...batches)=>({schemaVersion:1,task:'math',batches});
function request(routing={},extra={}){
  return {prompt:'6*7',targets,allowCloud:true,maxTokens:16,rates,mode:'fallback',routing:{
    policy:'difficulty-adaptive',task:'math',difficulty:'simple',minAccuracyPercent:80,
    evidenceTimeline:timeline(batch('2026-12-20',[98,97,20]),batch('2026-12-26',[98,10,20])),
    maxEvidenceAgeDays:30,...routing},...extra};
}
const ids=p=>p.targets.map(t=>t.targetId);
const opts={now};
const get=(p,id)=>p.routing.decision.targets.find(t=>t.targetId===id);
const chat=(text='42')=>Response.json({choices:[{message:{content:text},finish_reason:'stop'}],usage:{prompt_tokens:1,completion_tokens:1}});
const local=(text='42')=>Response.json({message:{content:text},done:true,done_reason:'stop'});
const evaluation=prompt=>({targets:targets.slice(0,2),cases:[{id:'q',prompt,reference:{kind:'number',expected:42}}],runs:[{caseId:'q',report:{results:targets.slice(0,2).map(t=>({targetId:t.id,provider:t.provider,model:t.model,status:'ok',finish:'stop',text:'42'})),provisionalTargetId:'premium'}}]});
const raw=(date,prompt,difficulty='simple')=>({difficulty,evaluatedOn:date,evaluation:evaluation(prompt)});

test('new measured regressions change model order without changing full reservation',()=>{
  const old=plan(request({evidenceTimeline:timeline(batch('2026-12-20',[98,97,20]))}),env,opts);
  const updated=plan(request(),env,opts);
  assert.equal(ids(old)[0],'budget');assert.equal(ids(updated)[0],'premium');
  assert.equal(updated.routing.decision.caseCount,200);
  assert.equal(get(updated,'budget').correct,107);
  assert.equal(updated.plannedEstimatedUsd,old.plannedEstimatedUsd);assert.equal(updated.plannedCloudCalls,old.plannedCloudCalls);
  const f=updated.routing.decision.freshness;
  assert.equal(f.asOf,'2026-12-27');assert.equal(f.expiredBatches,0);assert.equal(f.selectedBatches.length,2);
  assert.deepEqual(f.trend.find(t=>t.targetId==='budget'),{targetId:'budget',latestCorrect:10,latestCases:100,previousCorrect:97,previousCases:100,changePercentagePoints:-87});
});
test('expired good scores cannot keep a regressed model qualified',()=>{
  const old=batch('2026-10-01',[98,100,99]);const recent=batch('2026-12-26',[98,10,20]);
  const p=plan(request({evidenceTimeline:timeline(old,recent)}),env,opts);
  assert.equal(ids(p)[0],'premium');assert.equal(get(p,'budget').correct,10);
  assert.equal(p.routing.decision.caseCount,100);assert.equal(p.routing.decision.freshness.expiredBatches,1);
});
test('older bad scores leave the window and a recently improved model can qualify',()=>{
  const p=plan(request({evidenceTimeline:timeline(batch('2026-10-01',[97,5,0]),batch('2026-12-25',[98,97,10]))}),env,opts);
  assert.equal(ids(p)[0],'budget');assert.equal(p.routing.decision.freshness.expiredBatches,1);
});
test('UTC age uses inclusive calendar-day window, independent of time within UTC day',()=>{
  const t=timeline(batch('2026-12-20',[98,95,88]));
  for(const time of [Date.parse('2026-12-27T00:00:00Z'),now()]){
    const f=freshEvidence(configs,t,'math','simple',7,time);
    assert.equal(f.profile.caseCount,100);assert.equal(f.freshness.asOf,'2026-12-27');
  }
  assert.throws(()=>freshEvidence(configs,t,'math','simple',7,now()+DAY),/fresh_evidence_required/);
});
test('all-expired or missing selected tier refuses instead of using another difficulty',async()=>{
  for(const t of [timeline(batch('2026-01-01',[99,99,99])),timeline(batch('2026-12-26',[99,99,99],100,'complex'))]){
    await assert.rejects(race(request({evidenceTimeline:t}),{env,now,fetcher:()=>assert.fail('dispatch')}),/fresh_evidence_required/);
  }
});
test('future dates are rejected even in an unused difficulty',async()=>{
  const t=timeline(batch('2026-12-26',[98,95,88]),batch('2026-12-28',[98,95,88],100,'complex'));
  await assert.rejects(race(request({evidenceTimeline:t}),{env,now,fetcher:()=>assert.fail('dispatch')}),/future_evidence/);
});
test('invalid or rolled-over calendar dates are rejected',()=>{
  for(const date of ['2026-02-29','2026-02-30','2026-13-01','2026-12-1','2026-12-25T00:00:00Z','1969-12-31',null]){
    assert.throws(()=>plan(request({evidenceTimeline:timeline(batch(date,[99,99,99]))}),env,opts),/invalid_accuracy_profile/);
  }
});
test('leap day is accepted and different difficulty buckets may share one date',()=>{
  const t=timeline(batch('2024-02-29',[98,95,88]),batch('2024-02-29',[20,20,20],100,'complex'));
  const f=freshEvidence(configs,t,'math','simple',1,Date.parse('2024-03-01T00:00:00Z'));
  assert.equal(f.profile.caseCount,100);assert.equal(f.freshness.totalBatches,1);
});
test('same day and difficulty cannot be counted twice',()=>{
  const b=batch('2026-12-26',[98,95,88]);
  assert.throws(()=>plan(request({evidenceTimeline:timeline(b,b)}),env,opts),/invalid_accuracy_profile/);
});
test('malformed old or unused profiles cannot be silently ignored',()=>{
  for(const [date,difficulty] of [['2026-01-01','simple'],['2026-12-26','complex']]){
    const b=batch(date,[98,95,88],100,difficulty);b.profile.models[0].incorrect=100;
    assert.throws(()=>plan(request({evidenceTimeline:timeline(batch('2026-12-25',[98,95,88]),b)}),env,opts),/invalid_accuracy_profile/);
  }
});
test('newest contiguous whole batches are selected under the 200-case cap, without cherry picking',()=>{
  const t=timeline(batch('2026-12-20',[10,10,10],20),batch('2026-12-25',[90,90,90],100),batch('2026-12-26',[120,120,120],120));
  const a=freshEvidence(configs,t,'math','simple',30,now()),b=freshEvidence(configs,{...t,batches:t.batches.slice().reverse()},'math','simple',30,now());
  assert.deepEqual(a,b);assert.equal(a.profile.caseCount,120);
  assert.equal(a.freshness.excludedCaseLimitBatches,2);assert.equal(a.freshness.selectedBatches[0].evaluatedOn,'2026-12-26');
});
test('missing model in a selected batch counts against the entire shared denominator',()=>{
  const t=timeline(batch('2026-12-25',[98,95,88]),batch('2026-12-26',[98]));
  const f=freshEvidence(configs,t,'math','simple',30,now());
  const b=f.profile.models.find(m=>m.model==='fixture-cheap');
  assert.equal(f.profile.caseCount,200);assert.equal(b.correct,95);assert.equal(b.missing,100);
  assert.equal(f.freshness.trend.some(x=>x.targetId==='budget'),false);
});
test('aggregate sums all outcomes exactly and never inflates missing or failed results',()=>{
  const a=batch('2026-12-25',[60,80,90]),b=batch('2026-12-26',[60,80,90]);
  for(const z of [a,b])Object.assign(z.profile.models[0],{incorrect:20,incomplete:4,error:6,notCalled:3,missing:7});
  const f=freshEvidence(configs,timeline(a,b),'math','simple',30,now());
  assert.deepEqual(f.profile.models[0],{provider:'openai',model:'fixture-high',correct:120,incorrect:40,incomplete:8,error:12,notCalled:6,missing:14});
});
test('point trend requires both latest and previous attempted sample minima',()=>{
  const t=timeline(batch('2026-12-25',[8,8,8],10),batch('2026-12-26',[90,90,90],100));
  const f=freshEvidence(configs,t,'math','simple',30,now(),20);
  assert.deepEqual(f.freshness.trend,[]);
});
test('invalid bounds, wrong schema, unknown models or mismatched task fail closed',()=>{
  for(const age of [0,366,30.5,'30',undefined])assert.throws(()=>plan(request({maxEvidenceAgeDays:age}),env,opts),/invalid_(accuracy_profile|routing)/);
  const unknown=batch('2026-12-26',[98]);unknown.profile.models[0].model='never-configured';
  for(const t of [{schemaVersion:2,task:'math',batches:[batch('2026-12-26',[98])]},timeline(unknown),{...timeline(batch('2026-12-26',[98])),task:'code'},timeline()]){
    assert.throws(()=>plan(request({evidenceTimeline:t}),env,opts),/invalid_accuracy_profile/);
  }
  for(const t of [NaN,-1,1.5,Infinity,253402300800000])assert.throws(()=>plan(request(),env,{now:()=>t}),/invalid_time/);
});
test('mixed aggregate/difficulty profiles, freshness alone, and legacy routing misuse are refused',()=>{
  for(const fields of [{difficultyProfiles:{simple:profile([98,95,88])}},{policy:'accuracy-cost'},{evidenceTimeline:undefined},{maxEvidenceAgeDays:undefined}]){
    assert.throws(()=>plan(request(fields),env,opts),/invalid_routing/);
  }
});
test('strict request snapshot does not invoke timeline getters',()=>{
  const q=request();let hits=0;
  Object.defineProperty(q.routing.evidenceTimeline.batches[0],'evaluatedOn',{enumerable:true,get(){hits++;return '2026-12-25';}});
  assert.throws(()=>plan(q,env,opts),/invalid_routing/);assert.equal(hits,0);
});
test('automatic cascade uses fresh selected stratum and keeps reference private during dispatch',async()=>{
  const q=request({policy:'adaptive-cascade',difficulty:'auto',cascade:{acceptance:'reference',maxTargets:2}},{check:{kind:'exact-text',accepted:['42']}});
  const calls=[];
  const r=await race(q,{env,now,fetcher:async(url,options)=>{
    calls.push(url);const body=JSON.stringify(JSON.parse(options.body));
    assert.ok(!body.includes('evidenceTimeline')&&!body.includes('2026-12-26')&&!body.includes('accepted'));
    return calls.length===1?local('41'):chat();
  }});
  assert.equal(calls.length,2);assert.equal(r.provisionalTargetId,'premium');assert.equal(r.routing.decision.difficulty,'simple');
  assert.deepEqual(plan(q,env,opts).routing.decision,r.routing.decision);
});
test('expired evidence cannot bypass qualified cascade or fall back to an easy task',async()=>{
  const q=request({policy:'adaptive-cascade',difficulty:'auto',cascade:{acceptance:'qualified',maxTargets:1},evidenceTimeline:timeline(batch('2026-01-01',[100,100,100]))});
  await assert.rejects(race(q,{env,now,fetcher:()=>assert.fail('dispatch')}),/fresh_evidence_required/);
});
test('recent evidence still obeys privacy, consent, full call and cost reservation',async()=>{
  for(const extra of [{allowCloud:false},{privacy:{mode:'local_only'}},{maxCloudCalls:1},{maxTotalCalls:3},{estimatedBudgetUsd:0}]){
    await assert.rejects(race(request({},extra),{env,now,fetcher:()=>assert.fail('dispatch')}));
  }
});
test('one host clock snapshot is used for all timeline validation',()=>{
  let n=0;
  const p=plan(request(),env,{now:()=>{n++;return now();}});
  assert.equal(n,1);assert.equal(p.routing.decision.freshness.asOf,'2026-12-27');
});
test('optional approval-day pin requires a fresh plan when UTC day changes, never freezes the clock',async()=>{
  const q=request({evidenceAsOf:'2026-12-27'});
  assert.deepEqual(plan(q,env,opts),plan(request(),env,opts));
  await assert.rejects(race(q,{env,now:()=>now()+DAY,fetcher:()=>assert.fail('dispatch')}),/evidence_day_changed/);
  assert.throws(()=>plan(request({evidenceAsOf:'2026-12-28'}),env,opts),/evidence_day_changed/);
  assert.throws(()=>plan(request({evidenceAsOf:'2026-02-30'}),env,opts),/invalid_accuracy_profile/);
  assert.throws(()=>plan(request({evidenceTimeline:undefined,maxEvidenceAgeDays:undefined,evidenceAsOf:'2026-12-27',difficultyProfiles:{simple:profile([98,95,88])}}),env,opts),/invalid_routing/);
});
test('timeline builder emits deterministic sorted counts without raw texts or hashes',()=>{
  const a=raw('2026-12-24','Private older task'),b=raw('2026-12-26','Private newer task','complex');
  const t=buildEvidenceTimeline({task:'math',batches:[a,b]},env);
  assert.deepEqual(t,buildEvidenceTimeline({task:'math',batches:[b,a]},env));
  assert.equal(t.batches[0].evaluatedOn,'2026-12-26');assert.equal(t.batches[0].profile.models[0].correct,1);
  const text=JSON.stringify(t);assert.ok(!text.includes('Private')&&!text.includes('reference')&&!text.includes('prompt'));
});
test('timeline builder rejects normalized duplicates across days and across tiers',()=>{
  const a=raw('2026-12-24',' Café  42 ');
  for(const b of [raw('2026-12-26','Cafe\u0301 42'),raw('2026-12-24','Cafe\u0301 42','complex')]){
    assert.throws(()=>buildEvidenceTimeline({task:'math',batches:[a,b]},env),/invalid_accuracy_profile/);
  }
});
test('both builder and consumer reject oversized, sparse and ambiguous timelines',()=>{
  const b=raw('2026-12-24','fixture');const a=batch('2026-12-24',[98]);
  for(const xs of [[],[b,b],Array(25).fill(b),new Array(1),[{...b,extra:true}]]){
    assert.throws(()=>buildEvidenceTimeline({task:'math',batches:xs},env),/invalid_accuracy_profile/);
  }
  for(const xs of [[],[a,a],Array(25).fill(a),new Array(1),[{...a,extra:true}]]){
    assert.throws(()=>plan(request({evidenceTimeline:timeline(...xs)}),env,opts),/invalid_accuracy_profile/);
  }
});
