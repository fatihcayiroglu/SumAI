import test from 'node:test';
import assert from 'node:assert/strict';
import {judge,judgePlan} from '../scripts/judge.mjs';
import {acceptance,acceptancePlan} from '../scripts/acceptance.mjs';
import {batchAcceptance,batchPlan} from '../scripts/acceptance-batch.mjs';
import {combinedReview,combinedPlan} from '../scripts/combined.mjs';
const env={OPENAI_API_KEY:'fixture-openai-key',GROQ_API_KEY:'fixture-groq-key'};
const rate={inputUsdPerMillion:1,outputUsdPerMillion:1};
const j=()=>({prompt:'42?',candidates:[{label:'R1',text:'42',provider:'openai',model:'a'},{label:'R2',text:'42',provider:'ollama',model:'b'}],judge:{provider:'groq',model:'c'},allowCloud:true,approveCandidateTransfer:true,rate,estimatedBudgetUsd:1});
const a=()=>({provider:'openai',model:'a',allowCloud:true,rate,estimatedBudgetUsd:1});
const b=()=>({targets:[a()],allowCloud:true,maxCalls:1,maxCloudCalls:1,estimatedBudgetUsd:1});
const c=()=>({raceRequest:{prompt:'42?',targets:[{id:'a',provider:'openai',model:'a'},{id:'b',provider:'ollama',model:'b'}],allowCloud:true,rates:{a:rate}},judgeRequest:j(),limits:{maxCalls:3,maxCloudCalls:2,maxOutputTokens:2048,estimatedBudgetUsd:1}});
const error=code=>e=>e?.code===code;
const noCall=async()=>assert.fail('unexpected dispatch');
function mutate(obj,key,kind){let reads=0;delete obj[key];if(kind==='inherited')Object.setPrototypeOf(obj,{[key]:true});else if(kind==='hidden')Object.defineProperty(obj,key,{value:true});else Object.defineProperty(obj,key,{enumerable:true,get(){reads++;return true;}});return ()=>reads;}
for(const kind of ['inherited','hidden','getter']){
 test(`judge rejects ${kind} transfer approval`,async()=>{const x=j(),reads=mutate(x,'approveCandidateTransfer',kind);await assert.rejects(judge(x,{env,fetcher:noCall}),error('candidate_transfer_approval_required'));assert.equal(reads(),0);});
 test(`judge rejects ${kind} cloud approval`,()=>{const x=j(),reads=mutate(x,'allowCloud',kind);assert.throws(()=>judgePlan(x,env),error('judge_cloud_approval_and_budget_required'));assert.equal(reads(),0);});
 test(`acceptance rejects ${kind} cloud approval`,async()=>{const x=a(),reads=mutate(x,'allowCloud',kind);await assert.rejects(acceptance(x,{env,execute:true,fetcher:noCall}),error('acceptance_cloud_approval_and_budget_required'));assert.equal(reads(),0);});
}
test('batch execution rejects getter approval before copying',async()=>{const x=b(),reads=mutate(x,'allowCloud','getter');await assert.rejects(batchAcceptance(x,{env,execute:true,fetcher:noCall}),error('invalid_batch_input'));assert.equal(reads(),0);});
test('batch plan rejects inherited approval',()=>{const x=b();mutate(x,'allowCloud','inherited');assert.throws(()=>batchPlan(x,env),error('invalid_batch_input'));});
test('batch execution rejects nested target getter approval before copying',async()=>{const x=b(),reads=mutate(x.targets[0],'allowCloud','getter');await assert.rejects(batchAcceptance(x,{env,execute:true,fetcher:noCall}),error('invalid_batch_input'));assert.equal(reads(),0);});
test('combined review rejects getter transfer approval before copying',async()=>{const x=c(),reads=mutate(x.judgeRequest,'approveCandidateTransfer','getter');await assert.rejects(combinedReview(x,{env,fetcher:noCall}),error('invalid_combined_input'));assert.equal(reads(),0);});
test('combined review rejects getter race approval before copying',async()=>{const x=c(),reads=mutate(x.raceRequest,'allowCloud','getter');await assert.rejects(combinedReview(x,{env,fetcher:noCall}),error('invalid_combined_input'));assert.equal(reads(),0);});
test('combined plan rejects getter price without invoking it',()=>{const x=c();let reads=0;x.raceRequest.rates.a={inputUsdPerMillion:1,get outputUsdPerMillion(){reads++;return 1;}};assert.throws(()=>combinedPlan(x,env),error('invalid_combined_input'));assert.equal(reads,0);});
test('ordinary explicit approvals still plan',()=>{assert.equal(judgePlan(j(),env).status,'planned');assert.equal(acceptancePlan(a(),env).status,'planned');assert.equal(batchPlan(b(),env).status,'planned');assert.equal(combinedPlan(c(),env).status,'combined_planned');});
