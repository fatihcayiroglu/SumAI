import test from 'node:test';
import assert from 'node:assert/strict';
import {validateRetry,plannedAttempts,retryDelayMs,retryableResult,executeWithRetry,halfOpenGate,RETRYABLE_CATEGORIES} from '../scripts/resilience.mjs';
import {race} from '../scripts/race.mjs';

const env={SUMAI_OPENAI_MODEL:'test-gpt',OPENAI_API_KEY:'fake-secret',SUMAI_OLLAMA_MODEL:'test-local'};
const input=(more={})=>({prompt:'test question',providers:['openai'],allowCloud:true,...more});
const json=d=>new Response(JSON.stringify(d));
const chat=()=>json({choices:[{message:{content:'answer'},finish_reason:'stop'}],usage:{prompt_tokens:4,completion_tokens:3}});

test('validateRetry is optional and returns frozen defaults',()=>{
  assert.equal(validateRetry(undefined,1),null);
  const p=validateRetry({},2);
  assert.equal(p.maxAttempts,2);
  assert.equal(p.baseDelayMs,100);
  assert.equal(p.maxDelayMs,2000);
  assert.equal(p.jitterRatio,0.2);
  assert.deepEqual([...p.categories],['provider_server_error','rate_limit_or_quota']);
  assert.ok(Object.isFrozen(p));
  assert.ok(Object.isFrozen(p.categories));
});

test('validateRetry rejects unknown fields, getters, sparse and invalid categories',()=>{
  assert.throws(()=>validateRetry({unknown:1},1),{code:'invalid_retry'});
  const getter={};Object.defineProperty(getter,'maxAttempts',{enumerable:true,get(){return 2;}});
  assert.throws(()=>validateRetry(getter,1),{code:'invalid_retry'});
  const sparse=[];sparse.length=2;sparse[1]='provider_server_error';
  assert.throws(()=>validateRetry({categories:sparse},1),{code:'invalid_retry'});
  for(const bad of [{maxAttempts:1},{maxAttempts:4},{baseDelayMs:-1},{maxDelayMs:10,baseDelayMs:20},{jitterRatio:2},{jitterRatio:'x'},{categories:[]},{categories:['provider_server_error','provider_server_error']},{categories:['unknown']},{categories:['security_rejection']}])assert.throws(()=>validateRetry(bad,1),{code:'invalid_retry'});
});

test('validateRetry enforces the total attempt budget before dispatch',()=>{
  assert.equal(plannedAttempts(2,validateRetry({maxAttempts:3},2)),6);
  assert.throws(()=>validateRetry({maxAttempts:3},3),{code:'retry_budget_exceeded'});
  assert.throws(()=>validateRetry({maxAttempts:2},4),{code:'retry_budget_exceeded'});
  assert.throws(()=>validateRetry({maxAttempts:2},0),{code:'invalid_retry'});
});

test('retryDelayMs is exponential, bounded and deterministic under injected randomness',()=>{
  const policy=Object.freeze({baseDelayMs:100,maxDelayMs:250,jitterRatio:0.2,categories:[]});
  assert.equal(retryDelayMs(policy,1,{random:()=>0.5}),100);
  assert.equal(retryDelayMs(policy,2,{random:()=>0.5}),200);
  assert.equal(retryDelayMs(policy,3,{random:()=>0.5}),250);
  assert.ok(retryDelayMs(policy,3,{random:()=>1})<=250);
  assert.ok(retryDelayMs(policy,1,{random:()=>0})>=80);
  for(const sample of [-5,0,0.5,1,5,NaN,Infinity])assert.ok(retryDelayMs(policy,2,{random:()=>sample})<=250);
  assert.equal(retryDelayMs(policy,1,{random:()=>{throw new Error('bad')}}),100);
  assert.throws(()=>retryDelayMs(policy,0),{code:'invalid_retry'});
});

test('retryableResult never retries cancellation or unclassified errors',()=>{
  const policy={categories:['provider_server_error','rate_limit_or_quota']};
  assert.equal(retryableResult({status:'error',error:'http_503',errorCategory:'provider_server_error'},policy),true);
  assert.equal(retryableResult({status:'error',error:'http_429',errorCategory:'rate_limit_or_quota'},policy),true);
  assert.equal(retryableResult({status:'error',error:'http_401',errorCategory:'authentication_or_permission'},policy),false);
  assert.equal(retryableResult({status:'error',error:'cancelled',errorCategory:'provider_server_error'},policy),false);
  assert.equal(retryableResult({status:'error',error:'request_rejected'},policy),false);
  assert.equal(retryableResult({status:'ok'},policy),false);
});

test('executeWithRetry retries only configured categories and respects maximum attempts',async()=>{
  const policy=validateRetry({maxAttempts:3,baseDelayMs:0,maxDelayMs:0,jitterRatio:0,categories:['provider_server_error']},1);
  const seen=[];const delays=[];
  const ok=await executeWithRetry({policy,random:()=>0.5,sleepFn:async ms=>{delays.push(ms);},attempt:async n=>{seen.push(n);return n<3?{status:'error',error:'http_503',errorCategory:'provider_server_error'}:{status:'ok'};}});
  assert.deepEqual(seen,[1,2,3]);
  assert.equal(ok.attempts,3);
  assert.equal(ok.result.status,'ok');
  assert.deepEqual(delays,[0,0]);

  let calls=0;
  const stopped=await executeWithRetry({policy,attempt:async()=>{calls++;return {status:'error',error:'http_429',errorCategory:'rate_limit_or_quota'};}});
  assert.equal(calls,1);
  assert.equal(stopped.attempts,1);
});

test('executeWithRetry honors retry-after hints within the delay ceiling',async()=>{
  const policy=validateRetry({maxAttempts:2,baseDelayMs:10,maxDelayMs:5000,jitterRatio:0},1);
  const delays=[];let calls=0;
  const result=await executeWithRetry({policy,sleepFn:async ms=>{delays.push(ms);},attempt:async()=>{calls++;return calls===1?{status:'error',error:'http_429',errorCategory:'rate_limit_or_quota',retryAfterSeconds:1}:{status:'ok'};}});
  assert.equal(result.result.status,'ok');
  assert.deepEqual(delays,[1000]);

  const tiny=validateRetry({maxAttempts:2,baseDelayMs:0,maxDelayMs:100,jitterRatio:0},1);
  let tinyCalls=0;
  const skipped=await executeWithRetry({policy:tiny,sleepFn:async()=>{},attempt:async()=>{tinyCalls++;return {status:'error',error:'http_429',errorCategory:'rate_limit_or_quota',retryAfterSeconds:10};}});
  assert.equal(tinyCalls,1);
  assert.equal(skipped.attempts,1);
});

test('executeWithRetry respects deadline, cancellation and abort-aware sleep',async()=>{
  const policy=validateRetry({maxAttempts:3,baseDelayMs:100,maxDelayMs:1000,jitterRatio:0},1);
  let t=0,calls=0;
  const deadline=await executeWithRetry({policy,deadlineAt:50,now:()=>t,sleepFn:async ms=>{t+=ms;},attempt:async()=>{calls++;return {status:'error',error:'http_503',errorCategory:'provider_server_error'};}});
  assert.equal(deadline.attempts,1);

  const controller=new AbortController();let abortedCalls=0;
  const cancelled=await executeWithRetry({policy,signal:controller.signal,attempt:async()=>{abortedCalls++;controller.abort();return {status:'error',error:'http_503',errorCategory:'provider_server_error'};}});
  assert.equal(abortedCalls,1);
  assert.equal(cancelled.attempts,1);
  assert.ok(!cancelled.result||cancelled.result.status==='error');

  const pre=new AbortController();pre.abort();
  const none=await executeWithRetry({policy,signal:pre.signal,attempt:async()=>{throw new Error('must not run');}});
  assert.equal(none.attempts,0);
  assert.equal(none.result,null);
});

test('halfOpenGate blocks on cooldown and allows a single half-open probe',()=>{
  // RC86 design correction: results are recorded with the ticket of the admitted call.
  let now=1000;
  const gate=halfOpenGate({failureThreshold:2,cooldownMs:100,now:()=>now});
  const first=gate.allow('openai');
  assert.equal(first.allowed,true);assert.equal(first.state,'closed');
  const second=gate.allow('openai');
  assert.equal(gate.record('openai',{success:false,ticket:first.ticket}).state,'closed');
  assert.equal(gate.record('openai',{success:false,ticket:second.ticket}).state,'open');
  assert.equal(gate.allow('openai').allowed,false);
  now=1100;
  const probe=gate.allow('openai');
  assert.equal(probe.allowed,true);assert.equal(probe.state,'half_open');
  assert.equal(gate.allow('openai').allowed,false);
  assert.equal(gate.record('openai',{success:false,ticket:probe.ticket}).state,'open');
  assert.equal(gate.allow('openai').allowed,false);
  now=1200;
  const probe2=gate.allow('openai');
  assert.equal(probe2.allowed,true);
  assert.equal(gate.record('openai',{success:true,ticket:probe2.ticket}).state,'closed');
  assert.equal(gate.allow('openai').allowed,true);
});

test('race remains single-attempt unless retry is explicitly configured',async()=>{
  let calls=0;
  const r=await race(input(),{env,fetcher:async()=>{calls++;return new Response('x',{status:503});}});
  assert.equal(calls,1);
  assert.equal(r.results[0].attempts,undefined);
  assert.equal(r.retry,undefined);
  assert.equal(r.budget.attemptedCloudCalls,1);
});

test('race opt-in retry reserves the full cloud-call budget and reports attempts',async()=>{
  let calls=0;
  const r=await race(input({retry:{maxAttempts:2,baseDelayMs:0,maxDelayMs:0,jitterRatio:0},maxCloudCalls:2}),{env,fetcher:async()=>{calls++;return calls===1?new Response('x',{status:503}):chat();}});
  assert.equal(calls,2);
  assert.equal(r.status,'ok');
  assert.equal(r.results[0].attempts,2);
  assert.equal(r.budget.plannedCloudCalls,2);
  assert.equal(r.budget.attemptedCloudCalls,2);
  assert.equal(r.retry.maxAttempts,2);
});

test('race retry requires an explicit cloud-call ceiling and rejects excess budgets',async()=>{
  let calls=0;
  await assert.rejects(race(input({retry:{maxAttempts:2}}),{env,fetcher:async()=>{calls++;return chat();}}),{code:'cloud_call_limit'});
  await assert.rejects(race({prompt:'q',targets:[{id:'a',provider:'openai',model:'m1'},{id:'b',provider:'openai',model:'m2'},{id:'c',provider:'openai',model:'m3'}],allowCloud:true,retry:{maxAttempts:3}},{env,fetcher:async()=>{calls++;return chat();}}),{code:'retry_budget_exceeded'});
  await assert.rejects(race(input({retry:{maxAttempts:2,unknown:1},maxCloudCalls:2}),{env,fetcher:async()=>{calls++;return chat();}}),{code:'invalid_retry'});
  assert.equal(calls,0);
});

test('race never retries authentication or security rejections',async()=>{
  let calls=0;
  const r=await race(input({retry:{maxAttempts:2,baseDelayMs:0,maxDelayMs:0},maxCloudCalls:2}),{env,fetcher:async()=>{calls++;return new Response('denied',{status:401});}});
  assert.equal(calls,1);
  assert.equal(r.results[0].attempts,1);
  assert.equal(r.results[0].error,'http_401');
  assert.equal(r.budget.attemptedCloudCalls,1);
});

test('race retry respects the overall deadline and cancellation signal',async()=>{
  let calls=0;
  const r=await race(input({timeoutMs:1000,retry:{maxAttempts:2,baseDelayMs:0,maxDelayMs:0},maxCloudCalls:2}),{env,fetcher:async()=>{calls++;return new Response('x',{status:503});}});
  assert.equal(calls,2);
  assert.equal(r.results[0].attempts,2);
  assert.equal(r.status,'failed');

  const controller=new AbortController();controller.abort();let abortedCalls=0;
  const cancelled=await race(input({retry:{maxAttempts:2,baseDelayMs:0,maxDelayMs:0},maxCloudCalls:2}),{env,fetcher:async()=>{abortedCalls++;return chat();},signal:controller.signal});
  assert.equal(abortedCalls,0);
  assert.equal(cancelled.results[0].status,'not_called');
  assert.equal(cancelled.results[0].reason,'cancelled');
});


test('race planning exposes retry attempts and worst-case cost',async()=>{
  const {plan}=await import('../scripts/race.mjs');
  const p=plan(input({retry:{maxAttempts:2,baseDelayMs:0,maxDelayMs:0},maxCloudCalls:2,rates:{openai:{inputUsdPerMillion:1,outputUsdPerMillion:2}}}),env);
  assert.equal(p.retry.maxAttempts,2);
  assert.equal(p.plannedCloudCalls,2);
  assert.equal(p.targets.length,1);
  const twice=plan(input({retry:{maxAttempts:2,baseDelayMs:0,maxDelayMs:0},maxCloudCalls:2,rates:{openai:{inputUsdPerMillion:1,outputUsdPerMillion:2}}}),env);
  assert.equal(p.plannedEstimatedUsd,twice.plannedEstimatedUsd);
});
