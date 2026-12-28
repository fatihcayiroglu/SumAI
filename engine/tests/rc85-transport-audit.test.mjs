import test from 'node:test';
import assert from 'node:assert/strict';
import {selectCapableTargets} from '../scripts/providers.mjs';
import {parseProviderStream} from '../scripts/sse.mjs';
import {containsCredential} from '../scripts/credentials.mjs';
import {plan,race} from '../scripts/race.mjs';

test('selectCapableTargets never invokes target field or index accessors',()=>{
  let reads=0;
  const target={id:'a'};Object.defineProperty(target,'provider',{enumerable:true,get(){reads++;return reads<=3?'openai':'llamacpp';}});
  assert.throws(()=>selectCapableTargets([target],{tools:true}),{code:'invalid_providers'});
  assert.equal(reads,0);
  const id={provider:'openai'};Object.defineProperty(id,'id',{enumerable:true,get(){reads++;return 'a';}});
  assert.throws(()=>selectCapableTargets([id],{}),{code:'invalid_providers'});
  const slot=[];Object.defineProperty(slot,0,{enumerable:true,configurable:true,get(){reads++;return {id:'a',provider:'openai'};}});
  assert.throws(()=>selectCapableTargets(slot,{}),{code:'invalid_providers'});
  assert.equal(reads,0);
  assert.throws(()=>selectCapableTargets([Object.create({id:'a',provider:'openai'})],{}),{code:'invalid_providers'});
  const plain={id:'b',provider:'openai'};assert.equal(selectCapableTargets([plain],{tools:true}).eligible[0],plain);
});

test('stream collection settles on abort while a source read is pending and releases the source',async()=>{
  let released=0;
  const body={[Symbol.asyncIterator](){return {next:()=>new Promise(()=>{}),return:async()=>{released++;return {done:true};}};}};
  const c=new AbortController();setTimeout(()=>c.abort(),20);
  const outcome=await Promise.race([parseProviderStream(body,{protocol:'openai',signal:c.signal}).then(()=>'resolved',e=>e.code),new Promise(r=>setTimeout(()=>r('pending'),1000))]);
  assert.equal(outcome,'cancelled');
  assert.equal(released,1);
});

test('stream collection copies chunks from producers that reuse one buffer',async()=>{
  const parts=['data: {"choices":[{"delta":{"content":"hi"}}]}\n\n','data: [DONE]\n\n'];
  async function* reused(){const scratch=new Uint8Array(64);for(const p of parts){const b=Buffer.from(p);scratch.set(b);yield scratch.subarray(0,b.length);}}
  const r=await parseProviderStream(reused(),{protocol:'openai'});
  assert.equal(r.events.length,1);assert.equal(r.events[0].choices[0].delta.content,'hi');
});

test('escaped credential token after a line break and a stray backslash is detected',async()=>{
  const key='fixture-openai-secret',env={OPENAI_API_KEY:key};
  const text='Line one\nValue: \\"\\u0066ixture-openai-secret"';
  assert.equal(containsCredential(text,[key]),true);
  assert.equal(containsCredential('\\"\\u0066ixture-openai-secret"',[key]),true);
  const input={prompt:text,targets:[{id:'a',provider:'ollama',model:'fixture'}]};
  assert.throws(()=>plan(input,env),/credential_in_input/);
  const r=await race({...input,prompt:'Question'},{env,fetcher:async()=>new Response(JSON.stringify({message:{role:'assistant',content:text},done:true,done_reason:'stop',prompt_eval_count:1,eval_count:1}))});
  assert.equal(r.results[0].error,'credential_echo');assert.ok(!JSON.stringify(r).includes('ixture-openai-secret'));
  for(const t of ['Broken "\\q" then "ordinary"','Example: \\u0066ixture-openai-secret','\\\\"plain"'])assert.equal(containsCredential(t,[key]),false);
});
