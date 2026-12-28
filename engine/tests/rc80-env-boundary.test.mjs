import test from 'node:test';
import assert from 'node:assert/strict';
import {customEndpoint} from '../scripts/custom.mjs';
import {doctor} from '../scripts/doctor.mjs';
import {summarize} from '../scripts/benchmark.mjs';
import {updateHistory} from '../scripts/history.mjs';
import {plan} from '../scripts/race.mjs';
import {judgePlan} from '../scripts/judge.mjs';
import {combinedPlan} from '../scripts/combined.mjs';
import {batchPlan} from '../scripts/acceptance-batch.mjs';

function trappedEnv(getterKey,base={}){
  let calls=0;
  const env=Object.create({OPENAI_API_KEY:'secret'});
  Object.defineProperty(env,getterKey,{enumerable:true,get(){calls++;return 'secret';}});
  for(const [k,v] of Object.entries(base))Object.defineProperty(env,k,{value:v,enumerable:true,writable:true,configurable:true});
  return {env,calls:()=>calls};
}

test('customEndpoint never invokes env getters and ignores inherited config',()=>{
  const {env,calls}=trappedEnv('SUMAI_CUSTOM_ENDPOINT');
  assert.throws(()=>customEndpoint(env),/invalid_custom_endpoint/);
  assert.equal(calls(),0);
  const inherited=Object.create({SUMAI_CUSTOM_ENDPOINT:'https://api.example.com/v1/chat/completions',SUMAI_CUSTOM_TRUSTED_HOST:'api.example.com'});
  assert.throws(()=>customEndpoint(inherited),/invalid_custom_endpoint/);
});

test('doctor never invokes env getters and ignores inherited keys',()=>{
  const {env,calls}=trappedEnv('OPENAI_API_KEY',{SUMAI_OPENAI_MODEL:'model-ok'});
  const r=doctor(env,'22.16.0');
  assert.equal(calls(),0);
  assert.equal(r.providers.find(p=>p.provider==='openai').credential,'missing');
  const inherited=Object.create({OPENAI_API_KEY:'secret',SUMAI_OPENAI_MODEL:'model-ok'});
  assert.equal(doctor(inherited,'22.16.0').providers.find(p=>p.provider==='openai').credential,'missing');
});

test('benchmark never invokes env getters or leaks inherited secrets into model checks',()=>{
  const {env,calls}=trappedEnv('OPENAI_API_KEY');
  const runs=[{results:[{provider:'ollama',model:'secret',status:'not_called'}]}];
  assert.equal(summarize(runs,env).models[0].model,'secret');
  assert.equal(calls(),0);
  const inherited=Object.create({OPENAI_API_KEY:'secret'});
  assert.equal(summarize(runs,inherited).models[0].model,'secret');
});

test('history never invokes env getters and ignores inherited credentials',()=>{
  const report={results:[{provider:'ollama',model:'secret',status:'ok',finish:'stop',latencyMs:10}]};
  const input={report,targets:[{provider:'ollama',model:'secret'}]};
  const {env,calls}=trappedEnv('OPENAI_API_KEY');
  const r=updateHistory(input,env);
  assert.equal(calls(),0);
  assert.equal(r.history.length,1);
  const inherited=Object.create({OPENAI_API_KEY:'secret'});
  assert.equal(updateHistory(input,inherited).history[0].model,'secret');
});

test('race plan never invokes env getters and ignores inherited credentials',()=>{
  const request={prompt:'secret',targets:[{id:'local',provider:'ollama',model:'secret'}],allowCloud:false,maxCloudCalls:0};
  const {env,calls}=trappedEnv('OPENAI_API_KEY');
  assert.equal(plan(request,env).targets[0].model,'secret');
  assert.equal(calls(),0);
  const inherited=Object.create({OPENAI_API_KEY:'secret'});
  assert.equal(plan(request,inherited).targets[0].model,'secret');
});

test('judge plan never invokes env getters and ignores inherited credentials',()=>{
  const input={prompt:'secret',candidates:[{label:'R1',text:'secret',provider:'openai',model:'a'},{label:'R2',text:'second',provider:'anthropic',model:'b'}],judge:{provider:'ollama',model:'local'},approveCandidateTransfer:true};
  const {env,calls}=trappedEnv('OPENAI_API_KEY');
  assert.equal(judgePlan(input,env).targets[0].provider,'ollama');
  assert.equal(calls(),0);
  const inherited=Object.create({OPENAI_API_KEY:'secret'});
  assert.equal(judgePlan(input,inherited).targets[0].provider,'ollama');
});

test('combined plan never invokes env getters and ignores inherited credentials',()=>{
  const prompt='secret';
  const raceRequest={prompt,targets:[{id:'a',provider:'openai',model:'x'},{id:'b',provider:'anthropic',model:'y'}],allowCloud:true,maxCloudCalls:2,maxTotalCalls:2,maxTotalOutputTokens:2048,estimatedBudgetUsd:5,rates:{a:{inputUsdPerMillion:1,outputUsdPerMillion:1},b:{inputUsdPerMillion:1,outputUsdPerMillion:1}}};
  const judgeRequest={prompt,candidates:[{label:'R1',text:'one',provider:'openai',model:'x'},{label:'R2',text:'two',provider:'anthropic',model:'y'}],judge:{provider:'ollama',model:'local'},approveCandidateTransfer:true};
  const input={raceRequest,judgeRequest,limits:{maxCalls:3,maxCloudCalls:2,maxOutputTokens:4096,estimatedBudgetUsd:5}};
  let calls=0;
  const env=Object.create({GROQ_API_KEY:'inherited-secret'});
  env.OPENAI_API_KEY='openai-secret';env.ANTHROPIC_API_KEY='anthropic-secret';
  Object.defineProperty(env,'GROQ_API_KEY',{enumerable:true,get(){calls++;return 'secret';}});
  assert.equal(combinedPlan(input,env).status,'combined_planned');
  assert.equal(calls,0);
});

test('acceptance batch plan never invokes env getters',()=>{
  const input={targets:[{provider:'ollama',model:'local',allowCloud:false}],allowCloud:false,maxCalls:1,maxCloudCalls:0,estimatedBudgetUsd:0};
  const {env,calls}=trappedEnv('OPENAI_API_KEY');
  assert.equal(batchPlan(input,env).status,'planned');
  assert.equal(calls(),0);
});
