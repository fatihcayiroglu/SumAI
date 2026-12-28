import test from 'node:test';
import assert from 'node:assert/strict';
import {race} from '../scripts/race.mjs';
import {judge} from '../scripts/judge.mjs';
const cloudEnv={OPENAI_API_KEY:'fixture-openai-secret',GROQ_API_KEY:'fixture-groq-secret'};
const targets=[{id:'a',provider:'openai',model:'fixture-a'},{id:'b',provider:'groq',model:'fixture-b'}];
const rate=n=>({inputUsdPerMillion:0,outputUsdPerMillion:n*10000});
const request=(rates={a:rate(1),b:rate(2)},more={})=>({prompt:'Return 42',targets,allowCloud:true,maxTokens:10,rates,...more});
const chat=(usage={prompt_tokens:1,completion_tokens:10})=>Response.json({choices:[{message:{content:'42'},finish_reason:'stop'}],usage});
for(const mode of ['parallel','fallback'])test('observed decimal totals in '+mode,async()=>{
  const r=await race(request(undefined,{mode,...(mode==='fallback'?{check:{kind:'number',expected:43}}:{})}),{env:cloudEnv,fetcher:async()=>chat()});
  assert.equal(r.budget.attemptedCloudCalls,2);assert.equal(r.budget.observedEstimatedUsd,.3);
});
test('observed unknown cost stays unknown when one rate is absent',async()=>{
  const r=await race(request({a:rate(1)}),{env:cloudEnv,fetcher:async()=>chat()});assert.equal(r.budget.observedEstimatedUsd,null);
});
test('observed unknown cost stays unknown when one request fails',async()=>{
  const r=await race(request(),{env:cloudEnv,fetcher:async url=>url.includes('groq')?new Response('',{status:429}):chat()});assert.equal(r.budget.observedEstimatedUsd,null);
});
test('observed unknown cost stays unknown when usage is unsupported',async()=>{
  const r=await race(request(),{env:cloudEnv,fetcher:async url=>chat(url.includes('groq')?{prompt_tokens:1,completion_tokens:10,prompt_tokens_details:{audio_tokens:1}}:undefined)});assert.equal(r.budget.observedEstimatedUsd,null);
});
test('unattempted fallback cloud targets are not charged in observed estimate',async()=>{
  const r=await race(request(undefined,{mode:'fallback'}),{env:cloudEnv,fetcher:async()=>chat()});assert.equal(r.budget.observedEstimatedUsd,.1);assert.equal(r.budget.attemptedCloudCalls,1);
});
test('local-only observed cost is zero',async()=>{
  const r=await race({prompt:'Return 42',targets:[{id:'a',provider:'ollama',model:'fixture'}]},{env:{},fetcher:async()=>Response.json({message:{content:'42'},done:true,done_reason:'stop'})});assert.equal(r.budget.observedEstimatedUsd,0);
});
const review={prompt:'Question',candidates:[{label:'R1',text:'One',provider:'openai',model:'a'},{label:'R2',text:'Two',provider:'anthropic',model:'b'}],judge:{provider:'ollama',model:'fixture'},approveCandidateTransfer:true};
const verdict=synthesis=>Response.json({message:{role:'assistant',content:JSON.stringify({preferredLabel:'R1',rationale:'Reason',synthesis})},done:true,done_reason:'stop'});
for(const action of ['delete','replace'])test('decoded judge verdict retains initial credential check after '+action,async()=>{
  const env={OPENAI_API_KEY:'fixture-openai-secret'};
  const r=await judge(review,{env,fetcher:async()=>{if(action==='delete')delete env.OPENAI_API_KEY;else env.OPENAI_API_KEY='different-key';return verdict('Embedded JSON: {"value":"\\u0066ixture-openai-secret"}');}});
  assert.equal(r.status,'no_verdict');assert.equal(r.reason,'credential_echo');assert.ok(!JSON.stringify(r).includes('ixture-openai-secret'));
});
test('benign verdict works even when caller environment changes',async()=>{
  const env={OPENAI_API_KEY:'fixture-openai-secret'};
  const r=await judge(review,{env,fetcher:async()=>{delete env.OPENAI_API_KEY;return verdict('ordinary answer');}});assert.equal(r.status,'advisory_verdict');assert.equal(r.verdict.synthesis,'ordinary answer');
});
