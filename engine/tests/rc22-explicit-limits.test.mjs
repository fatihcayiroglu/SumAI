import test from 'node:test';
import assert from 'node:assert/strict';
import {plan,race} from '../scripts/race.mjs';
import {judge,judgePlan} from '../scripts/judge.mjs';
import {acceptance,acceptancePlan} from '../scripts/acceptance.mjs';
import {batchAcceptance} from '../scripts/acceptance-batch.mjs';
import {validateCheck} from '../scripts/verify.mjs';
const env={OPENAI_API_KEY:'fixture-openai-secret'};
const local={id:'local',provider:'ollama',model:'fixture'};
const cloud={id:'cloud',provider:'openai',model:'fixture-cloud'};
const req={prompt:'Return 42',targets:[local,cloud],allowCloud:true};
const forbidden=async()=>assert.fail('unexpected dispatch');
for(const [field,error] of Object.entries({maxTokens:'invalid_limits',timeoutMs:'invalid_limits',mode:'invalid_mode',maxCloudCalls:'cloud_call_limit',rates:'invalid_rates',maxConcurrency:'invalid_concurrency',maxTotalCalls:'invalid_total_limits',maxTotalOutputTokens:'invalid_total_limits'}))test('explicit null '+field+' rejects before dispatch',async()=>{const x={...req,[field]:null};assert.throws(()=>plan(x,env),new RegExp(error));await assert.rejects(race(x,{env,fetcher:forbidden}),new RegExp(error));});
test('omitted limits still use documented defaults',()=>{const p=plan(req,env);assert.equal(p.plannedCloudCalls,1);assert.equal(p.limits.maxTotalCalls,2);assert.equal(p.limits.reservedOutputTokens,1024);});
test('explicit zero cloud calls is not treated as omitted',()=>assert.throws(()=>plan({...req,maxCloudCalls:0},env),/cloud_call_limit/));
test('explicit zero cloud calls and omitted limits work for local target',()=>assert.equal(plan({...req,targets:[local],allowCloud:false,maxCloudCalls:0},{}).plannedCloudCalls,0));
test('explicit null numeric tolerance rejects before dispatch',async()=>{const check={kind:'number',expected:42,absoluteTolerance:null};assert.throws(()=>validateCheck(check),/invalid_check/);await assert.rejects(race({...req,check},{env,fetcher:forbidden}),/invalid_check/);});
test('zero and omitted numeric tolerance preserve exact comparison',()=>{for(const c of [{kind:'number',expected:42},{kind:'number',expected:42,absoluteTolerance:0}])assert.equal(validateCheck(c).absoluteTolerance,0);});
const smoke={provider:'ollama',model:'fixture'};
const j={prompt:'Return 42',candidates:[{label:'R1',provider:'openai',model:'a',text:'42'},{label:'R2',provider:'groq',model:'b',text:'42'}],judge:{provider:'ollama',model:'judge-fixture'},approveCandidateTransfer:true};
for(const field of ['maxTokens','timeoutMs']){
 test('acceptance rejects null '+field,async()=>{assert.throws(()=>acceptancePlan({...smoke,[field]:null},{}),/invalid_limits/);await assert.rejects(acceptance({...smoke,[field]:null},{env:{},execute:true,fetcher:forbidden}),/invalid_limits/);});
 test('judge rejects null '+field,async()=>{assert.throws(()=>judgePlan({...j,[field]:null},{}),/invalid_limits/);await assert.rejects(judge({...j,[field]:null},{env:{},fetcher:forbidden}),/invalid_limits/);});
}
test('batch with a later malformed target makes no first call',async()=>{await assert.rejects(batchAcceptance({targets:[smoke,{provider:'openai',model:'fixture',allowCloud:true,rate:{inputUsdPerMillion:1,outputUsdPerMillion:1},estimatedBudgetUsd:1,maxTokens:null}],allowCloud:true,maxCalls:2,maxCloudCalls:1,estimatedBudgetUsd:1},{env,execute:true,fetcher:forbidden}),/invalid_limits/);});
