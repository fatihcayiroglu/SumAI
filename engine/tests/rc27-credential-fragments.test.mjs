import test from 'node:test';
import assert from 'node:assert/strict';
import {containsCredential} from '../scripts/credentials.mjs';
import {plan,race} from '../scripts/race.mjs';
import {judgePlan,judge} from '../scripts/judge.mjs';
const key='fixture-openai-secret',env={OPENAI_API_KEY:key};
const escaped='\\u0066ixture-openai-secret';
const fragments=[`Here is JSON: {"value":"${escaped}"}`,`\`\`\`json\n{"value":"${escaped}"}\n\`\`\``,`Unmatched " then {"value":"${escaped}"}`,`Malformed {"value":"${escaped}"`, `Note: {"${escaped}":1,"safe":2}`];
const input=prompt=>({prompt,targets:[{id:'a',provider:'ollama',model:'fixture'}]});
const review=(prompt='Question',text='One')=>({prompt,candidates:[{label:'R1',text,provider:'openai',model:'a'},{label:'R2',text:'Two',provider:'anthropic',model:'b'}],judge:{provider:'ollama',model:'fixture'},approveCandidateTransfer:true});
const local=text=>new Response(JSON.stringify({message:{role:'assistant',content:text},done:true,done_reason:'stop',prompt_eval_count:10,eval_count:10}));
for(const [i,text] of fragments.entries()){
 test(`embedded credential ${i+1}: reject race input before dispatch`,async()=>{
  assert.throws(()=>plan(input(text),env),/credential_in_input/);
  let calls=0;await assert.rejects(race(input(text),{env,fetcher:async()=>{calls++;throw Error('unexpected');}}),/credential_in_input/);assert.equal(calls,0);
 });
 test(`embedded credential ${i+1}: suppress response text`,async()=>{
  const r=await race(input('Question'),{env,fetcher:async()=>local(text)});
  assert.equal(r.results[0].error,'credential_echo');assert.equal(r.provisionalTargetId,null);assert.ok(!JSON.stringify(r).includes('ixture-openai-secret'));
 });
}
test('judge rejects embedded quoted secret in candidate and question',()=>{
 for(const text of fragments){assert.throws(()=>judgePlan(review(text),env),/credential_in_input/);assert.throws(()=>judgePlan(review('Question',text),env),/credential_in_input/);}
});
test('judge suppresses escaped credential inside decoded verdict prose',async()=>{
 const r=await judge(review(),{env,fetcher:async()=>local(JSON.stringify({preferredLabel:'R1',rationale:'Reason',synthesis:fragments[1]}))});assert.equal(r.status,'no_verdict');assert.equal(r.reason,'credential_echo');assert.ok(!JSON.stringify(r).includes('ixture-openai-secret'));
});
test('valid escaped quote and backslash inside JSON string token',()=>{
 const other='secret"\\path';assert.equal(containsCredential('Prefix '+JSON.stringify(other)+' suffix',[other]),true);
});
test('ordinary escaped examples and unquoted escapes remain unchanged',()=>{
 for(const text of ['Example: \\u0066ixture-openai-secret','Markdown: {"safe":"\\u0041\\nB"}','Broken "\\q" then "ordinary"'])assert.equal(containsCredential(text,[key]),false);
});
test('long malformed prose plus escaped credential stays detectable',()=>{
 assert.equal(containsCredential('"\\q" '.repeat(10000)+fragments[1],[key]),true);
});
