import test from 'node:test';
import assert from 'node:assert/strict';
import {customEndpoint} from '../scripts/custom.mjs';
import {doctor} from '../scripts/doctor.mjs';
import {plan,race} from '../scripts/race.mjs';
import {acceptancePlan} from '../scripts/acceptance.mjs';
import {batchAcceptance} from '../scripts/acceptance-batch.mjs';
import {customFetch} from '../scripts/network.mjs';
const envFor=host=>({SUMAI_CUSTOM_ENDPOINT:`https://${host}/v1/chat/completions`,SUMAI_CUSTOM_TRUSTED_HOST:host,SUMAI_CUSTOM_API_KEY:'synthetic-key-55-custom',SUMAI_CUSTOM_MODEL:'fixture-model-55'});
const req={prompt:'Return 42.',providers:['custom'],allowCloud:true};
const smoke={provider:'custom',model:'fixture-model-55',allowCloud:true,rate:{inputUsdPerMillion:1,outputUsdPerMillion:1},estimatedBudgetUsd:1};
for(const host of ['xn--a.com','xn--abc.com','xn--0.com','a.xn--a'])test(`malformed ASCII IDNA ${host} fails configuration and planning`,()=>{
  const env=envFor(host); // Runtime URL acceptance varies; assert the application policy instead.
  assert.throws(()=>customEndpoint(env),{code:'invalid_custom_endpoint'});
  assert.throws(()=>plan(req,env),{code:'invalid_custom_endpoint'});
  const c=doctor(env).providers.find(x=>x.provider==='custom');assert.equal(c.endpoint,'missing_or_invalid');assert.equal(c.legacyReady,false);
});
test('malformed custom address rejected before any race dispatch',async()=>{
  let calls=0;await assert.rejects(race(req,{env:envFor('xn--a.com'),fetcher:async()=>{calls++;throw new Error('unexpected dispatch');}}),{code:'invalid_custom_endpoint'});assert.equal(calls,0);
});
test('malformed custom address rejected by single acceptance planner',()=>assert.throws(()=>acceptancePlan(smoke,envFor('xn--a.com')),{code:'invalid_custom_endpoint'}));
test('invalid custom address prevents entire batch, including preceding local target',async()=>{
  let calls=0;await assert.rejects(batchAcceptance({targets:[{provider:'ollama',model:'local-fixture'},smoke],allowCloud:true,maxCalls:2,maxCloudCalls:1,estimatedBudgetUsd:1},{execute:true,env:envFor('xn--a.com'),fetcher:async()=>{calls++;throw new Error('unexpected dispatch');}}),{code:'invalid_custom_endpoint'});assert.equal(calls,0);
});
test('valid ASCII IDNA and ordinary canonical hosts still plan',()=>{
  for(const host of ['xn--bcher-kva.de','vendor.net']){const env=envFor(host);assert.equal(customEndpoint(env),env.SUMAI_CUSTOM_ENDPOINT);assert.equal(plan(req,env).status,'planned');assert.equal(doctor(env).providers.find(x=>x.provider==='custom').legacyReady,true);}
});
test('transport still rejects malformed address before DNS or send',async()=>{
  let calls=0;await assert.rejects(customFetch(envFor('xn--a.com').SUMAI_CUSTOM_ENDPOINT,{headers:{},body:'{}'},{resolve:async()=>{calls++;return [];},send:()=>{calls++;}}),{code:'unsafe_custom_address'});assert.equal(calls,0);
});
