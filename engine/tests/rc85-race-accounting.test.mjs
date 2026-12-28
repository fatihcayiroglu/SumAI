import test from 'node:test';
import assert from 'node:assert/strict';
import {race} from '../scripts/race.mjs';
import {combinedPlan} from '../scripts/combined.mjs';

const env={OPENAI_API_KEY:'fixture-openai-secret',GROQ_API_KEY:'fixture-groq-secret',ANTHROPIC_API_KEY:'fixture-anthropic-secret'};
const rate={inputUsdPerMillion:1,outputUsdPerMillion:1};
const ok=()=>Response.json({choices:[{message:{content:'42'},finish_reason:'stop'}],usage:{prompt_tokens:10,completion_tokens:5}});
const retry={maxAttempts:2,baseDelayMs:0,maxDelayMs:0,jitterRatio:0,categories:['provider_server_error']};

test('combined reservation counts every planned race retry attempt as a call',()=>{
  const input=maxCalls=>({raceRequest:{prompt:'q',targets:[{id:'a',provider:'openai',model:'m1'},{id:'b',provider:'groq',model:'m2'}],allowCloud:true,maxTokens:10,retry:{maxAttempts:3},maxCloudCalls:6,rates:{a:rate,b:rate}},
    judgeRequest:{prompt:'q',candidates:[{label:'R1',text:'x',provider:'openai',model:'m1'},{label:'R2',text:'y',provider:'groq',model:'m2'}],judge:{provider:'anthropic',model:'j'},allowCloud:true,approveCandidateTransfer:true,estimatedBudgetUsd:1,rate,maxTokens:10},
    limits:{maxCalls,maxCloudCalls:7,maxOutputTokens:100,estimatedBudgetUsd:1}});
  assert.throws(()=>combinedPlan(input(3),env),{code:'combined_limit_exceeded'});
  const p=combinedPlan(input(7),env);
  assert.equal(p.reservation.calls,7);assert.equal(p.reservation.cloudCalls,7);
  assert.ok(p.reservation.calls>=p.reservation.cloudCalls);
});

test('retried cloud target never reports earlier failed attempts as zero observed cost',async()=>{
  let n=0;
  const r=await race({prompt:'q',targets:[{id:'a',provider:'openai',model:'m1'}],allowCloud:true,maxCloudCalls:2,rates:{a:rate},retry},{env,sleepFn:async()=>{},fetcher:async()=>++n===1?new Response('',{status:503}):ok()});
  assert.equal(n,2);assert.equal(r.results[0].status,'ok');assert.equal(r.budget.attemptedCloudCalls,2);
  assert.equal(r.budget.observedEstimatedUsd,null);
  // A first-attempt success keeps its exact observed estimate.
  const single=await race({prompt:'q',targets:[{id:'a',provider:'openai',model:'m1'}],allowCloud:true,maxCloudCalls:2,rates:{a:rate},retry},{env,sleepFn:async()=>{},fetcher:async()=>ok()});
  assert.equal(single.results[0].attempts,1);assert.equal(single.budget.observedEstimatedUsd,15/1e6);
});

test('retry never dispatches to a provider whose run-scoped circuit opened meanwhile',async()=>{
  const seen=[];
  const r=await race({prompt:'q',targets:[{id:'a',provider:'openai',model:'m1'},{id:'b',provider:'openai',model:'m2'}],allowCloud:true,maxCloudCalls:4,circuitBreaker:{failureThreshold:1},retry},
    {env,sleepFn:()=>new Promise(resolve=>setTimeout(resolve,30)),fetcher:async(url,o)=>{const m=JSON.parse(o.body).model;seen.push(m);return new Response('',{status:m==='m2'?401:503});}});
  assert.deepEqual(seen,['m1','m2']);
  assert.equal(r.circuit.states[0].open,true);
  assert.equal(r.results[0].status,'error');assert.equal(r.results[0].attempts,1);
  assert.equal(r.budget.attemptedCloudCalls,2);
});
