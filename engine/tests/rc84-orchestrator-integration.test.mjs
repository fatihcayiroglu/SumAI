import test from 'node:test';
import assert from 'node:assert/strict';
import {generateKeyPairSync} from 'node:crypto';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {signEntitlement} from '../scripts/license.mjs';
import {createUsageAccount} from '../scripts/usage-accounting.mjs';
import {runCommercialRace,runCommercialJudge,runCommercialCombined} from '../scripts/task-orchestrator.mjs';

const {publicKey,privateKey}=generateKeyPairSync('ed25519');
const NOW=1_800_000_000_000;
const publicKeys={k1:publicKey};
const entitlement=(plan='free',more={})=>signEntitlement({schemaVersion:1,licenseId:'lic-orch-1',plan,issuedAt:NOW-1000,expiresAt:NOW+86_400_000,keyId:'k1',deviceId:null,...more},privateKey,'k1');
const licenseOptions={publicKeys,nowMs:NOW,graceMs:0};
const spendPolicy={perTaskLimitUsd:1,dailyLimitUsd:5,monthlyLimitUsd:20};
const ollamaResponse=text=>new Response(JSON.stringify({message:{content:text},done:true,done_reason:'stop'}));
const chatResponse=text=>new Response(JSON.stringify({choices:[{message:{content:text},finish_reason:'stop'}],usage:{prompt_tokens:4,completion_tokens:3}}));
async function withAccount(fn){const dir=await mkdtemp(join(tmpdir(),'sumai-orch-'));try{const account=createUsageAccount({path:join(dir,'usage.json'),planId:'free',now:()=>NOW,leaseMs:60000});return await fn(account);}finally{await rm(dir,{recursive:true,force:true});}}
const localEnv={SUMAI_OLLAMA_MODEL:'test-local'};

test('single-target local race is a standard task and commits one usage unit',()=>withAccount(async account=>{
  let calls=0;
  const out=await runCommercialRace({input:{prompt:'q',providers:['ollama'],allowCloud:false},taskId:'r-1',envelope:entitlement(),licenseOptions,account,spendPolicy,env:localEnv,raceOptions:{fetcher:async()=>{calls++;return ollamaResponse('answer');}}});
  assert.equal(out.status,'completed');assert.equal(out.planned.targets.length,1);assert.equal(calls,1);
  const snap=await account.snapshot();assert.equal(snap.totalUsed,1);assert.equal(snap.advancedUsed,0);assert.equal(snap.reserved,0);
}));

test('multi-target local race is advanced and consumes one total + one advanced unit',()=>withAccount(async account=>{
  const out=await runCommercialRace({input:{prompt:'q',targets:[{id:'a',provider:'ollama',model:'m1'},{id:'b',provider:'ollama',model:'m2'}],allowCloud:false},taskId:'r-2',envelope:entitlement(),licenseOptions,account,spendPolicy,env:localEnv,raceOptions:{fetcher:async()=>ollamaResponse('answer')}});
  assert.equal(out.status,'completed');assert.equal(out.planned.targets.length,2);
  const snap=await account.snapshot();assert.equal(snap.totalUsed,1);assert.equal(snap.advancedUsed,1);assert.equal(snap.reserved,0);
}));

test('failed race releases usage and does not consume the allowance',()=>withAccount(async account=>{
  const out=await runCommercialRace({input:{prompt:'q',providers:['ollama'],allowCloud:false},taskId:'r-fail',envelope:entitlement(),licenseOptions,account,spendPolicy,env:localEnv,raceOptions:{fetcher:async()=>{throw new Error('provider down');}}});
  assert.equal(out.status,'released');assert.equal(out.result.status,'failed');
  const snap=await account.snapshot();assert.equal(snap.totalUsed,0);assert.equal(snap.reserved,0);
}));

test('spend policy blocks dispatch before reservation and explicit approval allows it',()=>withAccount(async account=>{
  let calls=0;
  await assert.rejects(runCommercialRace({input:{prompt:'q',providers:['ollama'],allowCloud:false},taskId:'r-spend',envelope:entitlement(),licenseOptions,account,estimateUsd:0.5,spendPolicy:{perTaskLimitUsd:0.1},env:localEnv,raceOptions:{fetcher:async()=>{calls++;return ollamaResponse('a');}}}),{code:'spend_limit_exceeded'});
  assert.equal(calls,0);assert.equal((await account.snapshot()).reserved,0);
  const out=await runCommercialRace({input:{prompt:'q',providers:['ollama'],allowCloud:false},taskId:'r-spend',envelope:entitlement(),licenseOptions,account,estimateUsd:0.5,spendPolicy:{perTaskLimitUsd:0.1},approved:true,env:localEnv,raceOptions:{fetcher:async()=>{calls++;return ollamaResponse('a');}}});
  assert.equal(out.status,'completed');assert.equal(calls,1);assert.equal((await account.snapshot()).totalUsed,1);
}));

test('cloud task without determinable pricing is rejected before any reservation',()=>withAccount(async account=>{
  const env={SUMAI_OPENAI_MODEL:'m',OPENAI_API_KEY:'fixture-openai-key'};
  await assert.rejects(runCommercialRace({input:{prompt:'q',providers:['openai'],allowCloud:true},taskId:'r-price',envelope:entitlement(),licenseOptions,account,spendPolicy,env,raceOptions:{fetcher:async()=>assert.fail('unexpected dispatch')}}),{code:'missing_price_estimate'});
  const snap=await account.snapshot();assert.equal(snap.totalUsed,0);assert.equal(snap.reserved,0);
}));

test('judge success commits an advanced task and no_verdict releases it',()=>withAccount(async account=>{
  const env={OPENAI_API_KEY:'fixture-openai-key',ANTHROPIC_API_KEY:'fixture-anthropic-key'};
  const input={prompt:'42?',candidates:[{label:'R1',text:'42',provider:'openai',model:'a'},{label:'R2',text:'42',provider:'anthropic',model:'b'}],judge:{provider:'ollama',model:'judge-local'},allowCloud:false,approveCandidateTransfer:true};
  const out=await runCommercialJudge({input,taskId:'j-1',envelope:entitlement(),licenseOptions,account,spendPolicy,env,judgeOptions:{fetcher:async()=>ollamaResponse(JSON.stringify({preferredLabel:'R1',rationale:'Direct answer',synthesis:'42'}))}});
  assert.equal(out.status,'completed');assert.equal(out.result.status,'advisory_verdict');
  let snap=await account.snapshot();assert.equal(snap.totalUsed,1);assert.equal(snap.advancedUsed,1);
  const failed=await runCommercialJudge({input,taskId:'j-2',envelope:entitlement(),licenseOptions,account,spendPolicy,env,judgeOptions:{fetcher:async()=>ollamaResponse('not json')}});
  assert.equal(failed.status,'released');assert.equal(failed.result.status,'no_verdict');
  snap=await account.snapshot();assert.equal(snap.totalUsed,1);assert.equal(snap.reserved,0);
}));

test('combined review executes through the gate and commits exactly one advanced task',()=>withAccount(async account=>{
  const rate={inputUsdPerMillion:1,outputUsdPerMillion:1};
  const input={raceRequest:{prompt:'42?',targets:[{id:'a',provider:'openai',model:'a'},{id:'b',provider:'ollama',model:'b'}],allowCloud:true,rates:{a:rate}},judgeRequest:{prompt:'42?',candidates:[{label:'R1',text:'42',provider:'openai',model:'a'},{label:'R2',text:'42',provider:'ollama',model:'b'}],judge:{provider:'groq',model:'c'},allowCloud:true,approveCandidateTransfer:true,rate,estimatedBudgetUsd:1},limits:{maxCalls:3,maxCloudCalls:2,maxOutputTokens:2048,estimatedBudgetUsd:1}};
  const env={OPENAI_API_KEY:'fixture-openai-key',GROQ_API_KEY:'fixture-groq-key'};
  const verdict=JSON.stringify({preferredLabel:'R1',rationale:'Both answer',synthesis:'42'});
  const out=await runCommercialCombined({input,taskId:'c-1',envelope:entitlement(),licenseOptions,account,spendPolicy,env,combinedOptions:{fetcher:async url=>url.includes('api.openai.com')?chatResponse('42'):url.includes('api.groq.com')?chatResponse(verdict):ollamaResponse('42')}});
  assert.equal(out.status,'completed');assert.equal(out.result.status,'advisory_verdict');
  const snap=await account.snapshot();assert.equal(snap.totalUsed,1);assert.equal(snap.advancedUsed,1);assert.equal(snap.reserved,0);
}));
