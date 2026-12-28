import test from 'node:test';
import assert from 'node:assert/strict';
import {race,plan,validate} from '../scripts/race.mjs';
const env={OPENAI_API_KEY:'fake-openai-key',GROQ_API_KEY:'fake-groq-key'};
const targets=[{id:'a',provider:'openai',model:'a'},{id:'b',provider:'openai',model:'b'},{id:'c',provider:'groq',model:'c'}];
const req=(more={})=>({prompt:'Explain a mutex',targets,allowCloud:true,...more});
const ok=()=>new Response(JSON.stringify({choices:[{message:{content:'A mutex protects a critical section.'},finish_reason:'stop'}]}));
const error=(status=503)=>new Response('ignored',{status});
const history=[{provider:'openai',model:'a',attempted:10,complete:8,p95LatencyMs:100},{provider:'openai',model:'b',attempted:10,complete:10,p95LatencyMs:200},{provider:'groq',model:'c',attempted:2,complete:2,p95LatencyMs:20}];
test('observed performance sorts by completion then p95, sparse samples last',()=>{const p=plan(req({routing:{policy:'observed-performance',history}}),env);assert.deepEqual(p.targets.map(t=>t.targetId),['b','a','c']);});
test('performance ties use latency and then original order',()=>{const rows=history.map(x=>({...x,attempted:10,complete:10,p95LatencyMs:x.model==='c'?50:100}));assert.deepEqual(plan(req({routing:{policy:'observed-performance',history:rows}}),env).targets.map(t=>t.targetId),['c','a','b']);});
test('minimum samples is configurable; empty history keeps original order',()=>{for(const [h,minSamples] of [[[],5],[history,11]])assert.deepEqual(plan(req({routing:{policy:'observed-performance',history:h,minSamples}}),env).targets.map(t=>t.targetId),['a','b','c']);});
test('history rejects unapproved model, duplicate, invalid counts and other policies',()=>{for(const routing of [{policy:'observed-performance'},{policy:'observed-performance',history:[{...history[0],model:'other'}]},{policy:'observed-performance',history:[history[0],history[0]]},{policy:'observed-performance',history:[{...history[0],complete:11}]},{policy:'observed-performance',history:[{...history[0],p95LatencyMs:-1}]},{policy:'given-order',history:[]},{policy:'observed-performance',history:[],minSamples:0}])assert.throws(()=>validate(req({routing}),env),/invalid_routing/);});
test('aggregate output reservation is conservative even in fallback',async()=>{let n=0;await assert.rejects(race(req({mode:'fallback',maxTokens:100,maxTotalOutputTokens:299}),{env,fetcher:async()=>{n++;return ok()}}),/total_limit_exceeded/);assert.equal(n,0);assert.equal(plan(req({maxTokens:100,maxTotalOutputTokens:300}),env).limits.reservedOutputTokens,300);});
test('total request limit rejects before dispatch',async()=>{let n=0;await assert.rejects(race(req({maxTotalCalls:2}),{env,fetcher:async()=>{n++;return ok()}}),/total_limit_exceeded/);assert.equal(n,0);});
test('invalid total limits and breaker fail closed',()=>{for(const more of [{maxTotalCalls:0},{maxTotalOutputTokens:12289},{maxTotalOutputTokens:2.2},{circuitBreaker:null},{circuitBreaker:{failureThreshold:0}},{circuitBreaker:{failureThreshold:1,extra:true}}])assert.throws(()=>validate(req(more),env),/invalid_total_limits|invalid_circuit_breaker/);});
test('quota opens provider circuit immediately, continues independent provider',async()=>{let n=0;const r=await race(req({maxConcurrency:1,circuitBreaker:{failureThreshold:6}}),{env,fetcher:async url=>{n++;return url.includes('openai.com')?error(429):ok()}});assert.equal(n,2);assert.equal(r.results[1].reason,'circuit_open');assert.equal(r.provisionalTargetId,'c');assert.equal(r.budget.attemptedCloudCalls,2);assert.deepEqual(r.circuit.states,[{provider:'openai',failures:1,open:true}]);});
test('breaker failure threshold applies to transport/server errors and resets per run',async()=>{const f=async url=>url.includes('openai.com')?error():ok();const r=await race(req({maxConcurrency:1,circuitBreaker:{failureThreshold:2}}),{env,fetcher:f});assert.equal(r.results[1].status,'error');assert.equal(r.circuit.states[0].open,true);const s=await race(req({maxConcurrency:1,circuitBreaker:{failureThreshold:1}}),{env,fetcher:async()=>ok()});assert.ok(s.results.every(x=>x.status==='ok'));});
test('fallback respects provider circuit and no automatic retry',async()=>{const r=await race(req({mode:'fallback',circuitBreaker:{failureThreshold:3}}),{env,fetcher:async url=>url.includes('openai.com')?error(401):ok()});assert.equal(r.results[1].reason,'circuit_open');assert.equal(r.provisionalTargetId,'c');});
test('breaker does not pretend to cancel already in-flight calls',async()=>{let n=0;const r=await race(req({maxConcurrency:2,circuitBreaker:{failureThreshold:1}}),{env,fetcher:async url=>{n++;await new Promise(r=>setTimeout(r,5));return url.includes('openai.com')?error(429):ok()}});assert.equal(n,3);assert.equal(r.results[1].status,'error');});
test('unused provider credential never dispatched to local or another provider',async()=>{for(const provider of ['groq','ollama']){let n=0;await assert.rejects(race(req({prompt:env.OPENAI_API_KEY,targets:[{id:'x',provider,model:'x'}],allowCloud:provider==='groq'}),{env,fetcher:async()=>{n++;return ok()}}),/credential_in_input/);assert.equal(n,0);}});
test('unused provider key echoed in response is rejected',async()=>{const r=await race(req({targets:[targets[2]]}),{env,fetcher:async()=>new Response(JSON.stringify({choices:[{message:{content:env.OPENAI_API_KEY},finish_reason:'stop'}]}))});assert.equal(r.results[0].error,'credential_echo');assert.ok(!JSON.stringify(r).includes(env.OPENAI_API_KEY));});
test('endpoint overrides and inline credentials rejected',()=>{for(const more of [{url:'https://evil.example'},{targets:[{...targets[0],url:'https://evil.example'}]},{targets:[{...targets[0],key:'inline'}]}])assert.throws(()=>validate(req(more),env),/unknown_input_field|invalid_providers/);});
test('non-printable, whitespace and oversized keys rejected before network',()=>{for(const key of ['abc def','abc\tdef','abc\rdef','x'.repeat(8193)])assert.throws(()=>validate(req(),{...env,OPENAI_API_KEY:key}),/missing_or_invalid_key_openai/);});

import {validateLimits} from '../scripts/policy.mjs';
test('direct limits reject inherited breaker threshold',()=>{
  assert.throws(()=>validateLimits({circuitBreaker:Object.create({failureThreshold:1})},1,100),/invalid_circuit_breaker/);
});
test('direct limits reject breaker accessors without invoking them',()=>{
  let calls=0;const circuitBreaker={get failureThreshold(){calls++;return 1;}};
  assert.throws(()=>validateLimits({circuitBreaker},1,100),/invalid_circuit_breaker/);assert.equal(calls,0);
});
test('direct limits reject hidden and symbol breaker fields',()=>{
  for(const circuitBreaker of [{failureThreshold:1,[Symbol('extra')]:true},Object.defineProperty({failureThreshold:1},'extra',{value:true})])assert.throws(()=>validateLimits({circuitBreaker},1,100),/invalid_circuit_breaker/);
});
