import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {recordPerformance,performanceWindow} from '../scripts/performance-monitor.mjs';
import {plan,race} from '../scripts/race.mjs';
import {recoveryAdvice} from '../scripts/recovery-advice.mjs';

const date='2026-12-28',recent='2026-12-27',baseline='2026-12-24';
const time=Date.parse(date+'T12:00:00Z'),now=()=>time,env={OPENAI_API_KEY:'fixture-performance-key-not-real'};
const a={id:'a',provider:'ollama',model:'alpha'},b={id:'b',provider:'lmstudio',model:'beta'},c={id:'c',provider:'llamacpp',model:'gamma'},cloud={id:'cloud',provider:'openai',model:'remote'};
const policy={asOf:date,recentDays:3,baselineDays:5,minSamples:5,preferredCompletionPercent:50,completionDropPoints:15,latencyIncreasePercent:50,minLatencyIncreaseMs:50};
const metric=(t,outcome='complete',latencyMs=100)=>({provider:t.provider,model:t.model,outcome,latencyMs:['uncertain','skipped'].includes(outcome)?null:latencyMs});
const obs=(runId,observedOn,results)=>({runId,observedOn,results});
const samples=(prefix,day,n,fn)=>Array.from({length:n},(_,i)=>obs(prefix+i,day,fn(i)));
const input=(runs,over={})=>({targets:[a,b],task:'math',evidence:{schemaVersion:1,task:'math',runs},policy:{...policy},...over});
const monitor=q=>performanceWindow(q,env,{now});
const row=(out,id)=>out.targets.find(t=>t.targetId===id);
const record=(report,over={})=>recordPerformance({runId:'run-1',observedOn:date,report,...over},env,{now});
const raceRow=(t,over={})=>({provider:t.provider,model:t.model,status:'ok',finish:t.provider==='ollama'?'stop':'stop',latencyMs:120,text:'private output',...over});
const routing=q=>({policy:'recent-performance',task:q.task,performanceEvidence:q.evidence,performancePolicy:q.policy});
const request=(q,over={})=>({prompt:'Private question: 6*7?',targets:q.targets,allowCloud:false,maxTokens:32,mode:'fallback',routing:routing(q),...over});
const reply=(provider,t='42')=>provider==='ollama'?Response.json({message:{content:t},done:true,done_reason:'stop'}):Response.json({choices:[{message:{content:t},finish_reason:'stop'}]});
const planQ=q=>plan(request(q),env,{now});
const invalid=(fn,code='invalid_performance_evidence')=>assert.throws(fn,{code});

test('record real race metadata and discard raw prompt/answer/report fields',async()=>{
  const report=await race({prompt:'Private question',targets:[a],allowCloud:false,maxTokens:32},{env,now,fetcher:async()=>reply('ollama','private answer')});
  const out=record(report);
  assert.equal(out.observation.results[0].outcome,'complete');
  assert.equal(out.observation.results[0].provider,a.provider);
  assert.ok(!JSON.stringify(out).includes('private answer'));
  assert.ok(!JSON.stringify(out).includes('Private question'));
});
test('record differentiates truncation, errors, skips, uncertainty and retries',()=>{
  const out=record({results:[raceRow(a,{finish:'length',attempts:2}),raceRow(b,{status:'error',latencyMs:15,error:'timeout'}),raceRow(c,{status:'not_called',attempts:0}),raceRow(cloud,{status:'not_called',attempts:1})]});
  assert.deepEqual(out.observation.results.map(r=>[r.outcome,r.latencyMs]),[['incomplete',120],['error',15],['skipped',null],['uncertain',null]]);
});
test('provider-specific completion and blocked responses are not guessed from text',()=>{
  const anth={provider:'anthropic',model:'model'},gem={provider:'gemini',model:'model'};
  const out=record({results:[raceRow(anth,{finish:'end_turn'}),raceRow(gem,{finish:'STOP'}),raceRow(a,{finish:'STOP'}),raceRow(b,{finish:'refusal'})]});
  assert.deepEqual(out.observation.results.map(r=>r.outcome),['complete','complete','incomplete','incomplete']);
});
test('raw private getters are not accessed, while metric getters are rejected',()=>{
  const report={get prompt(){assert.fail('prompt accessed');},results:[{...raceRow(a),get text(){assert.fail('answer accessed');}}]};
  assert.equal(record(report).observation.results[0].outcome,'complete');
  invalid(()=>record({results:[{...raceRow(a),get latencyMs(){assert.fail('metric getter invoked');}}]}));
});
test('record rejects malformed metrics, dates, duplicates and custom identity',()=>{
  for(const r of [raceRow(a,{latencyMs:-1}),raceRow(a,{finish:'raw error string'}),raceRow(a,{attempts:4}),raceRow(a,{attempts:0}),raceRow(a,{provider:'custom'}),raceRow(a,{model:'../x'})])
    invalid(()=>record({results:[r]}));
  invalid(()=>record({results:[raceRow(a),raceRow(a)]}));
  invalid(()=>record({results:[raceRow(a)]},{observedOn:'2026-02-30'}));
  invalid(()=>record({results:[raceRow(a)]},{observedOn:'2026-12-29'}),'future_performance_evidence');
});
test('run ID and model identity cannot carry configured credentials',()=>{
  const secret='fixture_key';
  invalid(()=>recordPerformance({runId:secret,observedOn:date,report:{results:[raceRow(a)]}},{OPENAI_API_KEY:secret},{now}));
  invalid(()=>recordPerformance({runId:'run',observedOn:date,report:{results:[raceRow(a,{model:secret})]}},{OPENAI_API_KEY:secret},{now}));
});
test('UTC windows are disjoint, inclusive and ignore strictly older valid runs',()=>{
  const runs=['2026-12-28','2026-12-26','2026-12-25','2026-12-21','2026-12-20'].map((d,i)=>obs('r'+i,d,[metric(a)]));
  const out=monitor(input(runs));
  assert.deepEqual(out.windows,{recent:{from:'2026-12-26',through:'2026-12-28',runs:2},baseline:{from:'2026-12-21',through:'2026-12-25',runs:2},expiredRuns:1});
  assert.equal(row(out,'a').recent.attempted,2);assert.equal(row(out,'a').baseline.attempted,2);
});
test('no observations leaves declared order and unknown evidence',()=>{
  const out=monitor(input([]));
  assert.deepEqual(out.orderedTargetIds,['a','b']);
  assert.equal(row(out,'a').status,'insufficient_recent');assert.equal(row(out,'b').recent.completionRate,null);
  assert.equal(row(out,'a').recent.completionInterval95,null);
  assert.equal(row(out,'a').completionDropDetected,false);
});
test('old good performance does not override insufficient recent evidence',()=>{
  const out=monitor(input([...samples('old',baseline,30,()=>[metric(a)]),...samples('new',recent,10,()=>[metric(b)])]));
  assert.deepEqual(out.orderedTargetIds,['b','a']);assert.equal(row(out,'a').baseline.complete,30);assert.equal(row(out,'a').status,'insufficient_recent');
});
test('Wilson lower completion bound prefers evidence strength over tiny perfect samples',()=>{
  const out=monitor(input(samples('r',recent,100,i=>[metric(b,i<98?'complete':'error'),...(i<5?[metric(a)]:[])])));
  assert.deepEqual(out.orderedTargetIds,['b','a']);
  assert.ok(row(out,'b').recent.completionInterval95.lower>row(out,'a').recent.completionInterval95.lower);
});
test('missing targets and skipped results are not fabricated as attempts',()=>{
  const out=monitor(input(samples('r',recent,10,i=>[metric(a,i<3?'complete':'skipped'),...(i<4?[metric(b)]:[])])));
  assert.equal(row(out,'a').recent.attempted,3);assert.equal(row(out,'a').recent.skipped,7);
  assert.equal(row(out,'b').recent.attempted,4);assert.equal(row(out,'a').recent.completionInterval95,null);
});
test('uncertain attempts reduce completion and suppress incomplete latency percentile',()=>{
  const out=monitor(input(samples('r',recent,10,i=>[metric(a,i===0?'uncertain':'complete')])));
  const r=row(out,'a').recent;assert.equal(r.attempted,10);assert.equal(r.complete,9);assert.equal(r.uncertain,1);
  assert.equal(r.p95LatencyMs,null);assert.equal(r.completionRate,.9);
});
test('failure latency is retained and nearest-rank p95 is exact',()=>{
  const out=monitor(input(samples('r',recent,20,i=>[metric(a,i===19?'error':'complete',(i+1)*10)])));
  const r=row(out,'a').recent;assert.equal(r.errors,1);assert.equal(r.p95LatencyMs,190);
});
test('well-supported completion drop alarms and de-prioritizes recently degraded model',()=>{
  const runs=[...samples('old',baseline,100,()=>[metric(a),metric(b)]),
    ...samples('new',recent,100,i=>[metric(a,i<75?'complete':'error'),metric(b,i<80?'complete':'error')])];
  // Both drop relative to their own baseline; make b stable by changing its baseline.
  for(let i=0;i<100;i++)runs[i].results[1]=metric(b,i<80?'complete':'error');
  const out=monitor(input(runs));
  assert.equal(row(out,'a').completionDropDetected,true);
  assert.equal(row(out,'a').status,'degraded_but_meets_preference');
  assert.equal(row(out,'b').completionDropDetected,false);assert.deepEqual(out.orderedTargetIds,['b','a']);
});
test('small samples with overlapping intervals do not create a completion alarm',()=>{
  const runs=[...samples('old',baseline,5,()=>[metric(a)]),...samples('new',recent,5,i=>[metric(a,i<3?'complete':'error')])];
  const out=monitor(input(runs));assert.equal(row(out,'a').comparisonAvailable,true);
  assert.equal(row(out,'a').completionDropDetected,false);
});
test('latency slowdown requires both relative and absolute thresholds',()=>{
  const make=slow=>monitor(input([...samples('old',baseline,10,()=>[metric(a,'complete',100)]),...samples('new',recent,10,()=>[metric(a,'complete',slow)])]));
  assert.equal(row(make(149),'a').latencyIncreaseDetected,false);
  assert.equal(row(make(150),'a').latencyIncreaseDetected,true);
  const x=input([...samples('old',baseline,10,()=>[metric(a,'complete',10)]),...samples('new',recent,10,()=>[metric(a,'complete',20)])]);
  assert.equal(row(monitor(x),'a').latencyIncreaseDetected,false);
});
test('zero baseline latency does not divide by zero',()=>{
  const out=monitor(input([...samples('old',baseline,10,()=>[metric(a,'complete',0)]),...samples('new',recent,10,()=>[metric(a,'complete',50)])]));
  assert.equal(row(out,'a').latencyIncreaseDetected,true);assert.equal(row(out,'a').latencyChangeMs,50);
  assert.ok(!JSON.stringify(out).includes('Infinity'));
});
test('below preference remains scheduled, not excluded; latency ties preserve given order',()=>{
  const x=input(samples('r',recent,10,()=>[metric(a,'error',20),metric(b,'error',20)]));
  const out=monitor(x);assert.equal(row(out,'a').status,'below_preference');assert.deepEqual(out.orderedTargetIds,['a','b']);
});
test('higher latency ranks later on equal recent completion evidence',()=>{
  const out=monitor(input(samples('r',recent,10,()=>[metric(a,'complete',200),metric(b,'complete',100)])));
  assert.deepEqual(out.orderedTargetIds,['b','a']);
});
test('reject duplicate run IDs even across expired dates and duplicate models in a run',()=>{
  invalid(()=>monitor(input([obs('dup','2026-12-01',[metric(a)]),obs('dup',recent,[metric(b)])])));
  invalid(()=>monitor(input([obs('dup',recent,[metric(a),metric(a)])])));
});
test('reject undeclared identities, custom target, mismatched task, malformed expired data',()=>{
  invalid(()=>monitor(input([obs('r',recent,[metric(c)])])));
  invalid(()=>monitor(input([],{targets:[{...a,provider:'custom'}]})));
  const x=input([]);x.evidence.task='code';invalid(()=>monitor(x));
  invalid(()=>monitor(input([obs('r','2026-12-01',[{...metric(a),text:'private'}])])));
});
test('strict policy shape, date pins, future data and clock validation',()=>{
  for(const change of [{recentDays:0},{baselineDays:91},{minSamples:1},{preferredCompletionPercent:0},{completionDropPoints:0},{latencyIncreasePercent:0},{minLatencyIncreaseMs:0},{extra:true}]){
    const x=input([]);Object.assign(x.policy,change);invalid(()=>monitor(x));
  }
  const x=input([]);x.policy.asOf='2026-12-27';invalid(()=>monitor(x),'performance_day_changed');
  invalid(()=>monitor(input([obs('future','2026-12-29',[metric(a)])])),'future_performance_evidence');
  invalid(()=>performanceWindow(input([]),env,{now:()=>NaN}),'invalid_time');
});
test('sparse arrays, accessors, extra fields and unknown latency shape refuse',()=>{
  invalid(()=>monitor(input(new Array(1))));
  invalid(()=>monitor({...input([]),get evidence(){assert.fail('getter executed');}}));
  invalid(()=>monitor(input([obs('r',recent,[{...metric(a,'skipped'),latencyMs:1}])])));
  invalid(()=>monitor(input([obs('r',recent,[{...metric(a,'complete'),latencyMs:null}])])));
});
test('evidence never exposes run identifiers or credentials to the plan',()=>{
  const x=input([obs('private-run-id',recent,[metric(a)])]);
  assert.ok(!JSON.stringify(monitor(x)).includes('private-run-id'));
  const bad=input([obs('fixture_key',recent,[metric(a)])]);
  invalid(()=>performanceWindow(bad,{OPENAI_API_KEY:'fixture_key'},{now}));
});
test('race plan uses recent evidence and reserves every target',()=>{
  const q=input(samples('r',recent,10,()=>[metric(a,'error'),metric(b)]));
  const p=planQ(q);
  assert.deepEqual(p.targets.map(t=>t.targetId),['b','a']);
  assert.equal(p.limits.reservedOutputTokens,64);assert.equal(p.routing.decision.status,'performance_analyzed');
  assert.deepEqual(p.routing.decision.orderedTargetIds,['b','a']);
});
test('fallback dispatch uses same order, respects verification and does not expand pool',async()=>{
  const q=input(samples('r',recent,10,()=>[metric(a,'error'),metric(b)])),seen=[];
  const out=await race(request(q,{check:{kind:'number',expected:42}}),{env,now,fetcher:async(url)=>{
    const p=url.includes(':1234')?'lmstudio':'ollama';seen.push(p);return reply(p,p==='lmstudio'?'41':'42');
  }});
  assert.deepEqual(seen,['lmstudio','ollama']);assert.equal(out.provisionalTargetId,'a');
  assert.equal(out.results[0].verification.passed,false);
});
test('parallel dispatch retains all targets and existing winner policy',async()=>{
  const q=input(samples('r',recent,10,()=>[metric(a,'error'),metric(b)])),seen=[];
  const out=await race(request(q,{mode:'parallel',maxConcurrency:1,check:{kind:'number',expected:42}}),{env,now,fetcher:async(url)=>{
    const p=url.includes(':1234')?'lmstudio':'ollama';seen.push(p);return reply(p,p==='lmstudio'?'41':'42');
  }});
  assert.deepEqual(seen,['lmstudio','ollama']);assert.equal(out.provisionalTargetId,'a');
});
test('capability filtering still applies, with full original reservations',()=>{
  const q=input(samples('r',recent,10,()=>[metric(a,'error'),metric(c)]),{targets:[a,c]});
  const p=plan(request(q,{routing:{...routing(q),requirements:{tools:true}}}),env,{now});
  assert.deepEqual(p.targets.map(t=>t.targetId),['a']);assert.equal(p.limits.reservedOutputTokens,64);
  assert.deepEqual(p.routing.decision.orderedTargetIds,['a']);
});
test('cloud consent, privacy, cost and output limits remain binding before calls',async()=>{
  const q=input([], {targets:[a,cloud]});
  const r=request(q,{rates:{cloud:{inputUsdPerMillion:1,outputUsdPerMillion:10}}});
  for(const bad of [r,{...r,allowCloud:true,privacy:{mode:'local_only'}},{...r,allowCloud:true,estimatedBudgetUsd:0},{...r,allowCloud:true,maxTotalCalls:1}]){
    await assert.rejects(race(bad,{env,now,fetcher:()=>assert.fail('unexpected dispatch')}));
  }
});
test('no mixed accuracy or sticky policies, unsupported fields or malformed evidence',()=>{
  const q=input([]),r=request(q);
  for(const extra of [{session:{previousTargetId:'a'}},{history:[]},{minSamples:5},{accuracyProfile:{}},{capabilities:{a:['math']}},{performancePolicy:undefined},{task:undefined},{policy:'given-order'}])
    assert.throws(()=>plan({...r,routing:{...r.routing,...extra}},env,{now}));
});
test('planning date change refuses before transport or reusing stale approval',async()=>{
  const r=request(input([]));
  await assert.rejects(race(r,{env,now:()=>time+86400000,fetcher:()=>assert.fail('dispatch')}),{code:'performance_day_changed'});
});
test('race validation snapshots clock once for privacy and performance',()=>{
  const r=request(input([]),{privacy:{mode:'local_only'}});let reads=0;
  const p=plan(r,env,{now:()=>{reads++;return time;}});
  assert.equal(p.routing.decision.asOf,date);assert.equal(reads,1);
});
test('RC98 reconstructs previous dated performance policy with its original time',async()=>{
  const q=input(samples('r',recent,10,()=>[metric(a,'error'),metric(b)]));
  const r=request(q),report=await race(r,{env,now,fetcher:async()=>new Response('',{status:503})});
  const alt={prompt:r.prompt,targets:[c],allowCloud:false,maxTokens:32};
  const out=recoveryAdvice({originalRequest:r,originalPlannedAtMs:time,report,alternatives:[{id:'new',request:alt}],limits:{maxCalls:3,maxCloudCalls:0,maxOutputTokens:96,estimatedBudgetUsd:0},history:[],minSamples:5,ranking:'reliability_first'},env,{now:()=>time+86400000});
  assert.equal(out.recommendedAlternativeId,'new');assert.equal(out.priorReservation.calls,2);
});
test('offline CLI record/analyze and invalid execution options',()=>{
  const path=fileURLToPath(new URL('../scripts/performance-monitor.mjs',import.meta.url)),today=new Date().toISOString().slice(0,10);
  const invoke=(args,value)=>spawnSync(process.execPath,[path,...args],{input:JSON.stringify(value),encoding:'utf8',env:{}});
  const rc=invoke(['--record'],{runId:'sample',observedOn:today,report:{results:[raceRow(a)]}});
  assert.equal(rc.status,0,rc.stdout);
  const x=input([]);x.policy.asOf=today;x.evidence.runs=[JSON.parse(rc.stdout).observation];
  const ac=invoke(['--analyze'],x);assert.equal(ac.status,0,ac.stdout);assert.equal(JSON.parse(ac.stdout).status,'performance_analyzed');
  assert.equal(invoke(['--execute'],x).status,1);
});
test('attempt coverage exposes missing and skipped observations without inventing quality',()=>{
  const out=monitor(input(samples('r',recent,10,i=>[metric(a,i<3?'complete':'skipped'),...(i<4?[metric(b)]:[])])));
  assert.equal(row(out,'a').recent.attemptCoverage,.3);
  assert.equal(row(out,'a').recent.missing,0);
  assert.equal(row(out,'b').recent.attemptCoverage,.4);
  assert.equal(row(out,'b').recent.missing,6);
});
test('recentHistory exports only adequate and fully observed latency samples',()=>{
  const out=monitor(input(samples('r',recent,10,i=>[metric(a,i===0?'uncertain':'complete'),metric(b)])));
  assert.deepEqual(out.recentHistory,[{provider:b.provider,model:b.model,attempted:10,complete:10,p95LatencyMs:100}]);
});
test('monitor recentHistory feeds RC98 recovery ranking without automatically executing',async()=>{
  const evidence=monitor(input(samples('r',recent,20,i=>[metric(b,i<12?'complete':'error'),metric(c)]),{targets:[b,c]}));
  const original={prompt:'task',targets:[a],allowCloud:false,maxTokens:32};
  const report=await race(original,{env,now,fetcher:async()=>new Response('',{status:503})});
  const out=recoveryAdvice({originalRequest:original,originalPlannedAtMs:time,report,
    alternatives:[{id:'b',request:{...original,targets:[b]}},{id:'c',request:{...original,targets:[c]}}],
    limits:{maxCalls:2,maxCloudCalls:0,maxOutputTokens:64,estimatedBudgetUsd:0},history:evidence.recentHistory,minSamples:5,ranking:'reliability_first'},env,{now});
  assert.equal(out.recommendedAlternativeId,'c');assert.equal(out.execution,'not_run');
});
