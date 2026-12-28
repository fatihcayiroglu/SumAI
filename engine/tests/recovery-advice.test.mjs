import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {race,validate} from '../scripts/race.mjs';
import {recoveryAdvice} from '../scripts/recovery-advice.mjs';

const now=()=>Date.parse('2026-12-28T12:00:00Z');
const env={OPENAI_API_KEY:'fixture-openai-secret-not-real',GROQ_API_KEY:'fixture-groq-secret-not-real',ANTHROPIC_API_KEY:'fixture-anthropic-secret-not-real'};
const a={id:'a',provider:'ollama',model:'alpha'}, b={id:'b',provider:'lmstudio',model:'beta'}, c={id:'c',provider:'vllm',model:'gamma'};
const cloud={id:'cloud',provider:'openai',model:'model-a'},other={id:'other',provider:'groq',model:'model-b'};
const rate={inputUsdPerMillion:1,outputUsdPerMillion:10};
const request=(target=a,over={})=>({prompt:'Private task: answer 42.',targets:[target],allowCloud:false,maxTokens:32,...over});
const priced=(target=cloud,over={})=>request(target,{allowCloud:true,rates:{[target.id]:rate},...over});
const chat=(text='wrong',finish='stop')=>Response.json({choices:[{message:{content:text},finish_reason:finish}]});
const ollama=(text='wrong',finish='stop')=>Response.json({message:{content:text},done:true,done_reason:finish});
const check={kind:'exact-text',accepted:['42']};
const alternative=(id,request)=>({id,request});
const state=(originalRequest,report,alternatives=[alternative('next',request(b))],over={})=>({originalRequest,originalPlannedAtMs:now(),report,alternatives,limits:{maxCalls:12,maxCloudCalls:6,maxOutputTokens:2000,estimatedBudgetUsd:1},history:[],minSamples:10,ranking:'reliability_first',...over});
const advice=x=>recoveryAdvice(x,env,{now});
const run=(r,fetcher=async()=>new Response('',{status:503}),over={})=>race(r,{env,fetcher,now,...over});
const reason=(x,r)=>assert.equal(advice(x).alternatives[0].reason,r);
const history=(t,complete,attempted=100,p95LatencyMs=100)=>({provider:t.provider,model:t.model,attempted,complete,p95LatencyMs});
const failed=async()=>state(request(),await run(request()));
test('actual failed race produces offline model alternative and retains prior reserve',async()=>{
  const x=await failed(),out=advice(x);
  assert.equal(out.status,'recovery_advised');assert.equal(out.execution,'not_run');
  assert.equal(out.approval,'fresh_user_approval_required');assert.equal(out.recommendedAlternativeId,'next');
  assert.equal(out.findings[0].reason,'provider_server_error');assert.equal(out.priorReservation.calls,1);
  assert.deepEqual(out.alternatives[0].combined,{calls:2,cloudCalls:0,outputTokens:64,estimatedUsd:0});
});
test('provider errors hold every model and ID on that provider',async()=>{
  for(const status of [401,403,429,500,400]){
    const x=state(priced(),await run(priced(),async()=>new Response('',{status})),[alternative('next',priced({...cloud,id:'alias',model:'different'}))]);
    reason(x,'provider_on_hold');
  }
});
test('timeout blocks provider without treating timed out calls as free',async()=>{
  const r=request(a,{timeoutMs:100}),report=await run(r,()=>new Promise(()=>{}));
  const out=advice(state(r,report));assert.equal(out.findings[0].reason,'timeout');assert.equal(out.priorReservation.calls,1);
});
test('credential echo holds the whole recovery, with no raw response or credential output',async()=>{
  const report=await run(request(),async()=>ollama(env.OPENAI_API_KEY));
  const out=advice(state(request(),report));assert.equal(out.holdReason,'security_incident_manual_review');
  assert.equal(out.recommendedAlternativeId,null);assert.ok(!JSON.stringify(out).includes(env.OPENAI_API_KEY));
});
test('missing dispatch report requires manual reconciliation',()=>{
  const out=advice(state(request(),null));assert.equal(out.holdReason,'unknown_dispatch_manual_reconciliation');
  assert.equal(out.priorReservation.calls,1);assert.equal(out.recommendedAlternativeId,null);
});
test('cancelled race cannot advise new calls',async()=>{
  const signal=AbortSignal.abort(),report=await run(request(),()=>assert.fail('dispatch'),{signal});
  const out=advice(state(request(),report));assert.equal(out.holdReason,'cancelled_no_new_calls');
});
test('known complete result needs no retry even if report falsely denies verification',async()=>{
  const r=request(a,{check}),report=await run(r,async()=>ollama('42'));
  report.results[0].verification.passed=false;report.provisionalTargetId=null;
  const out=advice(state(r,report));assert.equal(out.holdReason,'complete_candidate_available');
});
test('failed check recomputed; forged success cannot suppress a real mismatch',async()=>{
  const r=request(a,{check}),report=await run(r,async()=>ollama('wrong'));
  report.results[0].verification.passed=true;report.provisionalTargetId='a';
  const out=advice(state(r,report,[alternative('next',request(b,{check}))]));
  assert.equal(out.findings[0].reason,'reference_or_check_failed');assert.equal(out.recommendedAlternativeId,'next');
  assert.ok(!JSON.stringify(out).includes('Private task'));assert.ok(!JSON.stringify(out).includes('wrong'));
});
test('truncated response is not complete; repeated model cannot be relabelled',async()=>{
  const r=request(),report=await run(r,async()=>ollama('42','length'));
  const x=state(r,report,[alternative('next',request({...a,id:'new-id'}))]);
  reason(x,'previously_attempted_model');assert.equal(advice(x).findings[0].reason,'truncated_response');
  x.alternatives[0].request=request({...a,model:'new-model'});assert.equal(advice(x).recommendedAlternativeId,'next');
});
test('contradictory fallback-complete marker refuses report',async()=>{
  const r=request(a,{targets:[a,b],mode:'fallback'}),report=await run(r);
  report.results[1]={provider:b.provider,targetId:b.id,model:b.model,status:'not_called',reason:'fallback_complete'};
  assert.throws(()=>advice(state(r,report)),/inconsistent_prior_report/);
});
test('missing response, shuffled targets or changed reservation cannot pass consistency checks',async()=>{
  const r=request(a,{targets:[a,b]}),report=await run(r);
  for(const mutate of [x=>x.results.pop(),x=>x.results.reverse(),x=>x.budget.plannedCloudCalls++,x=>x.limits.reservedOutputTokens++,x=>x.budget.plannedEstimatedUsd=0.1]){
    const copy=structuredClone(report);mutate(copy);assert.throws(()=>advice(state(r,copy)),/inconsistent_prior_report/);
  }
});
test('unknown arbitrary error strings and attempt counts refuse without echo',async()=>{
  const x=await failed();x.report.results[0].error='private transport details';assert.throws(()=>advice(x),/inconsistent_prior_report/);
  x.report.results[0].error='timeout';x.report.results[0].attempts=2;assert.throws(()=>advice(x),/inconsistent_prior_report/);
});
test('no prompt, check, privacy or cloud consent change',async()=>{
  const r=request(a,{check,privacy:{mode:'local_only'}}),report=await run(r);
  const base=request(b,{check,privacy:{mode:'local_only'}});
  for(const next of [{...base,prompt:'changed'},{...base,check:undefined},{...base,privacy:undefined},{...base,allowCloud:true}]){
    reason(state(r,report,[alternative('next',next)]),'task_or_policy_changed');
  }
});
test('full context must stay exact and cannot reach new recipients',async()=>{
  const ctx=targets=>({approveTransfer:true,inputBudgetTokens:1000,modelWindows:targets.map(t=>({targetId:t.id,contextTokens:4000})),blocks:[{id:'secret-context',text:'Private context',required:true,priority:1,dependsOn:[],allowedTargetIds:targets.map(t=>t.id)}]});
  const r=request(a,{context:ctx([a])}),report=await run(r,async()=>ollama('partial','length'));
  const next=request(b,{context:ctx([b])});
  reason(state(r,report,[alternative('next',next)]),'new_context_recipient');
  next.context.blocks[0].text='changed';reason(state(r,report,[alternative('next',next)]),'task_or_policy_changed');
});
test('alternative cannot silently introduce automatic retries',async()=>{
  const x=await failed();x.alternatives[0].request.retry={maxAttempts:2,baseDelayMs:10,maxDelayMs:10};
  const out=advice(x);assert.equal(out.recommendedAlternativeId,null);
  assert.ok(['retry_not_allowed','invalid_alternative_request'].includes(out.alternatives[0].reason));
});
test('full fallback pool is reserved even if only first model succeeds or fails',async()=>{
  const r=request(a,{targets:[a,b],mode:'fallback'}),report=await run(r);
  const x=state(r,report,[alternative('next',request(c))]);x.limits.maxCalls=2;
  reason(x,'aggregate_limit_exceeded');assert.equal(advice(x).priorReservation.calls,2);
});
test('cloud estimates unknown fail closed even if observed billing is forged to zero',async()=>{
  const r=priced(cloud,{rates:undefined}),report=await run(r);
  report.budget.observedEstimatedUsd=0;
  reason(state(r,report),'prior_estimate_unknown');
});
test('alternative unpriced call cannot be recommended',async()=>{
  const r=priced(),report=await run(r);
  reason(state(r,report,[alternative('next',priced(other,{rates:undefined}))]),'missing_alternative_estimate');
});
test('aggregate exact price and cloud call limits include failed original',async()=>{
  const r=priced(),report=await run(r);
  const x=state(r,report,[alternative('next',priced(other))]);
  const base=advice(x),total=base.alternatives[0].combined.estimatedUsd;
  x.limits.estimatedBudgetUsd=total;assert.equal(advice(x).recommendedAlternativeId,'next');
  x.limits.estimatedBudgetUsd=total-0.0000001;reason(x,'aggregate_budget_exceeded');
  x.limits.estimatedBudgetUsd=1;x.limits.maxCloudCalls=1;reason(x,'aggregate_limit_exceeded');
});
test('alternatives are mutually exclusive; both may fit individually, not cumulatively',async()=>{
  const x=await failed();x.alternatives.push(alternative('also',request(c)));x.limits.maxCalls=2;
  const out=advice(x);assert.deepEqual(out.rankedAlternativeIds,['next','also']);assert.equal(out.alternatives[1].combined.calls,2);
});
test('measured Wilson lower completion bound, not raw rate or factual accuracy, drives ranking',async()=>{
  const x=await failed();x.alternatives.push(alternative('also',request(c)));
  x.history=[history(b,10,10),history(c,98,100)];
  const out=advice(x);assert.equal(out.recommendedAlternativeId,'also');
  assert.ok(out.alternatives[1].evidence.minCompletionLower95>out.alternatives[0].evidence.minCompletionLower95);
});
test('missing or insufficient history is not invented, measured alternatives rank first',async()=>{
  const x=await failed();x.alternatives.push(alternative('also',request(c)));x.history=[history(b,1,1),history(c,1,10)];
  const out=advice(x);assert.equal(out.recommendedAlternativeId,'also');assert.equal(out.alternatives[0].evidence.minCompletionLower95,null);
});
test('cost-first ranking may prefer less expensive local model despite strong cloud evidence',async()=>{
  const r=priced(),report=await run(r),x=state(r,report,[alternative('local',request(b)),alternative('cloud',priced(other))]);
  x.history=[history(other,100)];assert.equal(advice(x).recommendedAlternativeId,'cloud');
  x.ranking='cost_first';assert.equal(advice(x).recommendedAlternativeId,'local');
});
test('history duplicate, undeclared and impossible counts fail closed',async()=>{
  const x=await failed();
  for(const h of [[history(b,1),history(b,2)],[history(c,1)],[history(b,101)]]){
    x.history=h;assert.throws(()=>advice(x),/invalid_recovery_history/);
  }
});
test('getters, sparse arrays and secret-bearing alternative IDs are refused',async()=>{
  const x=await failed();assert.throws(()=>advice({...x,get history(){assert.fail('getter executed');}}),/invalid_recovery_advice/);
  assert.throws(()=>advice({...x,alternatives:new Array(1)}),/invalid_recovery_advice/);
  const secret='fixture_secret',e={...env,GROQ_API_KEY:secret};x.alternatives[0].id=secret;
  assert.throws(()=>recoveryAdvice(x,e,{now}),/credential_in_input/);
});
test('original provider recovery hold survives an elapsed cooldown',async()=>{
  const r=request(a,{recovery:[{provider:'ollama',category:'timeout',untilMs:now()+1000,allowProbe:false}]});
  const report=await run(r,()=>assert.fail('dispatch'));
  const x=state(r,report,[alternative('next',request({...a,model:'new'}))]);
  const out=recoveryAdvice(x,env,{now:()=>now()+2000});assert.equal(out.alternatives[0].reason,'provider_on_hold');
});
test('validation uses injected clock for historical recovery dates',()=>{
  const r=request(a,{recovery:[{provider:'ollama',category:'timeout',untilMs:1000,allowProbe:true}]});
  assert.equal(validate(r,env,{now:()=>0}).recovery[0].decision,'cooldown_active');
  assert.equal(validate(r,env,{now:()=>1001}).recovery[0].decision,'single_probe');
});
test('CLI has no execution mode and returns metadata only',async()=>{
  const x=await failed(),path=fileURLToPath(new URL('../scripts/recovery-advice.mjs',import.meta.url));
  const run=argv=>spawnSync(process.execPath,[path,...argv],{input:JSON.stringify({...x,originalPlannedAtMs:0}),encoding:'utf8',env:{}});
  const planned=run(['--plan']);assert.equal(planned.status,0,planned.stdout);assert.equal(JSON.parse(planned.stdout).execution,'not_run');
  assert.equal(run([]).status,1);assert.equal(run(['--execute']).status,1);
});
test('prior retry budget remains reserved and unknown earlier failures hold provider',async()=>{
  const r=request(a,{retry:{maxAttempts:2,baseDelayMs:0,maxDelayMs:0}});
  let calls=0;const report=await run(r,async()=>++calls===1?new Response('',{status:503}):ollama('partial','length'));
  assert.equal(calls,2);const x=state(r,report,[alternative('next',request({...a,model:'other'}))]);
  reason(x,'provider_on_hold');assert.equal(advice(x).priorReservation.calls,2);
  x.alternatives[0].request=request(b);x.limits.maxCalls=2;reason(x,'aggregate_limit_exceeded');
});
test('a provider hold applies to every declared alternative target, not just eligible targets',async()=>{
  const r=request(),report=await run(r);
  const next=request(b,{targets:[b,{...a,model:'other'}],mode:'fallback'});
  reason(state(r,report,[alternative('next',next)]),'provider_on_hold');
});
test('qualified cascade cannot be replaced by ordinary routing',async()=>{
  const profile={schemaVersion:1,task:'math',caseCount:100,models:[{provider:a.provider,model:a.model,correct:100,incorrect:0,incomplete:0,error:0,notCalled:0,missing:0}]};
  const r=request(a,{mode:'fallback',routing:{policy:'adaptive-cascade',task:'math',difficulty:'simple',minAccuracyPercent:80,minSamples:10,cascade:{acceptance:'qualified',maxTargets:1},difficultyProfiles:{simple:profile}}});
  const report=await run(r,async()=>ollama('partial','length'));
  reason(state(r,report),'task_or_policy_changed');
  const p={...profile,models:[{...profile.models[0],provider:b.provider,model:b.model}]};
  const q=request(b,{mode:'fallback',routing:{...r.routing,difficultyProfiles:{simple:p}}});
  assert.equal(advice(state(r,report,[alternative('next',q)])).recommendedAlternativeId,'next');
  q.routing.minAccuracyPercent=70;reason(state(r,report,[alternative('next',q)]),'task_or_policy_changed');
});
test('refusal and tool-request outcomes require manual review rather than evasion',async()=>{
  const r=request(),report=await run(r,async()=>ollama('not appropriate','length'));
  for(const finish of ['blocked','refusal','tool_calls']){
    report.results[0].finish=finish;assert.equal(advice(state(r,report)).holdReason,'response_requires_manual_review');
  }
});
test('a successful fallback skip is compatible but later dispatch after success is not',async()=>{
  const r=request(a,{targets:[a,b],mode:'fallback'}),report=await run(r,async()=>ollama('42'));
  assert.equal(advice(state(r,report)).holdReason,'complete_candidate_available');
  report.results[1]={targetId:b.id,provider:b.provider,model:b.model,status:'error',error:'timeout'};
  assert.throws(()=>advice(state(r,report)),/inconsistent_prior_report/);
});
test('a replacement must not have independent cooldown or probe holds',async()=>{
  const x=await failed();
  x.alternatives[0].request.recovery=[{provider:b.provider,category:'timeout',untilMs:now()+1000,allowProbe:false}];
  reason(x,'alternative_has_recovery_hold');
});
test('previous circuit protection cannot be dropped or weakened',async()=>{
  const r=request(a,{circuitBreaker:{failureThreshold:1}}),report=await run(r);
  const x=state(r,report);reason(x,'task_or_policy_changed');
  x.alternatives[0].request.circuitBreaker={failureThreshold:2};reason(x,'task_or_policy_changed');
  x.alternatives[0].request.circuitBreaker={failureThreshold:1};assert.equal(advice(x).recommendedAlternativeId,'next');
});
