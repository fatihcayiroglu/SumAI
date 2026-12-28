import test from 'node:test';
import assert from 'node:assert/strict';
import {race} from '../scripts/race.mjs';
import {readResponseBytes} from '../scripts/response-body.mjs';
const env={SUMAI_OLLAMA_MODEL:'fixture'};
const input={prompt:'fixture',providers:['ollama'],timeoutMs:100};
const payload=JSON.stringify({message:{content:'42'},done:true,done_reason:'stop'});
const delay=ms=>new Promise(r=>setTimeout(r,ms));
const response=()=>new Response(payload);

test('transport ignoring abort cannot return a successful late response',async()=>{
 const r=await race(input,{env,fetcher:async()=>{await delay(180);return response();}});
 assert.equal(r.results[0].error,'timeout');assert.equal(r.provisionalTargetId,null);
});
test('late open response is disposed even after race returns',async()=>{
 let cancelled=false,delivered=false;let stream;let timer;
 const r=await race(input,{env,fetcher:async()=>{await delay(180);stream=new ReadableStream({start(c){c.enqueue(Buffer.from(payload));timer=setTimeout(()=>c.close(),250);},cancel(){cancelled=true;clearTimeout(timer);}});delivered=true;return new Response(stream);}});
 assert.equal(r.results[0].error,'timeout');assert.equal(delivered,false);
 await delay(140);assert.equal(delivered,true);assert.equal(cancelled,true);assert.equal(stream.locked,false);
});
test('stalled custom response body is cancelled at deadline',async()=>{
 let cancelled=false,timer;
 const stream=new ReadableStream({start(c){timer=setTimeout(()=>{c.enqueue(Buffer.from(payload));c.close();},180);},cancel(){cancelled=true;clearTimeout(timer);}});
 const r=await race(input,{env,fetcher:async()=>new Response(stream)});
 assert.equal(r.results[0].error,'timeout');assert.equal(cancelled,true);assert.equal(stream.locked,false);
});
test('reader rejects pre-aborted signal and releases lock',async()=>{
 const ctrl=new AbortController();ctrl.abort();let cancelled=false;
 const stream=new ReadableStream({start(c){c.enqueue(Buffer.from('abc'));c.close();},cancel(){cancelled=true;}});
 await assert.rejects(readResponseBytes({body:stream},ctrl.signal),{name:'AbortError'});assert.equal(cancelled,true);assert.equal(stream.locked,false);
});
test('reader cancellation does not wait for underlying cancel promise',async()=>{
 const ctrl=new AbortController();let cancelled=false;
 const stream=new ReadableStream({cancel(){cancelled=true;return new Promise(()=>{});}});
 const timer=setTimeout(()=>ctrl.abort(),30);
 // Independent fallback keeps the regression bounded even on a broken implementation.
 let safety;try{await assert.rejects(Promise.race([readResponseBytes({body:stream},ctrl.signal),new Promise((_,r)=>{safety=setTimeout(()=>r(new Error('reader did not settle')),250);})]),{name:'AbortError'});assert.equal(cancelled,true);assert.equal(stream.locked,false);}finally{clearTimeout(timer);clearTimeout(safety);}
});
test('successful custom transport is not aborted after completion',async()=>{
 let signal;const r=await race(input,{env,fetcher:async(_u,o)=>{signal=o.signal;return response();}});assert.equal(r.results[0].status,'ok');await delay(150);assert.equal(signal.aborted,false);
});
test('late transport rejection is handled without an unhandled rejection',async()=>{
 const r=await race(input,{env,fetcher:async()=>{await delay(180);throw new Error('fixture');}});assert.equal(r.results[0].error,'timeout');await delay(120);
});
test('a transport that never settles still returns a timeout',async()=>{
 let watchdog;
 try{
  const r=await Promise.race([race(input,{env,fetcher:()=>new Promise(()=>{})}),new Promise((_,reject)=>{watchdog=setTimeout(()=>reject(new Error('transport did not settle')),1000);})]);
  assert.equal(r.results[0].error,'timeout');
 }finally{clearTimeout(watchdog);}
});
