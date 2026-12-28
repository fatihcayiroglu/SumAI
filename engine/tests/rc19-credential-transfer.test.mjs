import test from 'node:test';
import assert from 'node:assert/strict';
import {plan,race} from '../scripts/race.mjs';
import {judgePlan,judge} from '../scripts/judge.mjs';
import {containsCredential} from '../scripts/credentials.mjs';
const env={OPENAI_API_KEY:'fixture-openai-secret',ANTHROPIC_API_KEY:'fixture-anthropic-secret'};
const bad=[
 '{"value":"\\u0066ixture-openai-secret"}',
 '{"\\u0066ixture-openai-secret":1}',
 '{"value":"\\u0066ixture-openai-secret","value":"safe"}',
 '[{"deep":["\\u0066ixture-openai-secret"]}]',
 '"\\u0066ixture-openai-secret"',
 '{"unused":"\\u0066ixture-anthropic-secret"}'
];
const request=(prompt,provider='ollama')=>({prompt,targets:[{id:'a',provider,model:'fixture-model'}],allowCloud:provider!=='ollama'});
const review=(prompt='Question',text='One')=>({prompt,candidates:[{label:'R1',text,provider:'openai',model:'a'},{label:'R2',text:'Two',provider:'anthropic',model:'b'}],judge:{provider:'ollama',model:'fixture'},approveCandidateTransfer:true});
for(const [i,prompt] of bad.entries()){
 test(`escaped credential ${i+1}: race plan and local/cloud execution reject before transport`,async()=>{
  let calls=0;const fetcher=async()=>{calls++;throw Error('unexpected');};
  for(const provider of ['ollama','openai']){assert.throws(()=>plan(request(prompt,provider),env),/credential_in_input/);await assert.rejects(race(request(prompt,provider),{env,fetcher}),/credential_in_input/);}
  assert.equal(calls,0);
 });
 test(`escaped credential ${i+1}: judge rejects question and candidate before transport`,async()=>{
  let calls=0;for(const x of [review(prompt),review('Question',prompt)]){assert.throws(()=>judgePlan(x,env),/credential_in_input/);await assert.rejects(judge(x,{env,fetcher:async()=>{calls++;throw Error('unexpected');}}),/credential_in_input/);}
  assert.equal(calls,0);
 });
}
test('ordinary escaped JSON remains eligible for both local race and judge',()=>{
 const text='{"value":"\\u0041\\nB"}';assert.equal(plan(request(text),env).status,'planned');assert.equal(judgePlan(review(text,text),env).status,'planned');
});
test('ordinary text containing a literal configured secret still fails',()=>assert.throws(()=>plan(request('Text fixture-openai-secret'),env),/credential_in_input/));
test('literal backslash examples not interpreted as decoded secret outside JSON',()=>assert.equal(containsCredential('Example: \\u0066ixture-openai-secret',Object.values(env)),false));
test('deep standalone JSON uses iterative token scanning',()=>assert.equal(containsCredential('['.repeat(5000)+'"\\u0066ixture-openai-secret"'+']'.repeat(5000),Object.values(env)),true));
