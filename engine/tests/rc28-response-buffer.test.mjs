import test from 'node:test';
import assert from 'node:assert/strict';
import {readResponseBytes,MAX_RESPONSE_BYTES} from '../scripts/response-body.mjs';
import {race} from '../scripts/race.mjs';
const request={prompt:'Return a response',providers:['ollama']};
const env={SUMAI_OLLAMA_MODEL:'fixture'};
const body=text=>Buffer.from(JSON.stringify({message:{content:text},done:true,done_reason:'stop'}));
const stream=(chunks)=>new Response(new ReadableStream({pull(c){const x=chunks.next();if(x.done)c.close();else c.enqueue(x.value);}}));
function* split(bytes,n){for(let i=0;i<bytes.length;i+=n)yield bytes.subarray(i,i+n);}
test('fragmented UTF-8 response preserves exact bytes and candidate',async()=>{
 const text='Türkçe 🐺 日本語';const bytes=body(text);
 const r=await race(request,{env,fetcher:async()=>stream(split(bytes,1))});assert.equal(r.results[0].text,text);assert.equal(r.provisionalTargetId,'ollama');
});
test('many tiny chunks preserve every byte through buffer growth',async()=>{
 const bytes=Buffer.from(Array.from({length:100000},(_,i)=>i%251));const actual=await readResponseBytes(stream(split(bytes,1)));assert.deepEqual(actual,bytes);
});
test('exact 2 MB accepted across irregular fragments',async()=>{
 const bytes=Buffer.alloc(MAX_RESPONSE_BYTES,0x61);const actual=await readResponseBytes(stream(split(bytes,7919)));assert.deepEqual(actual,bytes);
});
test('one byte beyond 2 MB rejected across chunks',async()=>{
 const bytes=Buffer.alloc(MAX_RESPONSE_BYTES+1,0x61);await assert.rejects(readResponseBytes(stream(split(bytes,8192))),{code:'response_too_large'});
});
test('zero length chunks do not change data',async()=>{
 const actual=await readResponseBytes(stream([Buffer.alloc(0),Buffer.from('x'),Buffer.alloc(0),Buffer.from('y')][Symbol.iterator]()));assert.equal(actual.toString(),'xy');
});
test('buffer only exposes initialized bytes',async()=>{
 const actual=await readResponseBytes(stream([Buffer.from('abc')][Symbol.iterator]()));assert.equal(actual.length,3);assert.equal(actual.toString(),'abc');
});
test('empty stream produces zero bytes',async()=>{assert.equal((await readResponseBytes(stream([][Symbol.iterator]()))).length,0);});
test('missing response body rejected',async()=>{await assert.rejects(readResponseBytes(new Response(null)),{code:'empty_body'});});
test('nonbyte chunks are rejected and stream cancelled',async()=>{
 let cancelled=false;const response={body:new ReadableStream({start(c){c.enqueue('not bytes');},cancel(){cancelled=true;}})};
 await assert.rejects(readResponseBytes(response),{code:'invalid_json'});assert.equal(cancelled,true);assert.equal(response.body.locked,false);
});
test('invalid split UTF-8 stays rejected',async()=>{
 const bytes=body('abc');bytes[bytes.indexOf('abc')]=0xff;const r=await race(request,{env,fetcher:async()=>stream(split(bytes,1))});assert.equal(r.results[0].error,'invalid_json');assert.equal(r.provisionalTargetId,null);
});
test('oversize cancellation need not settle and reader lock released',async()=>{
 const response=new Response(new ReadableStream({start(c){c.enqueue(Buffer.alloc(MAX_RESPONSE_BYTES+1));},cancel(){return new Promise(()=>{});}}));
 await assert.rejects(readResponseBytes(response),{code:'response_too_large'});assert.equal(response.body.locked,false);
});
test('stream errors reject and release lock',async()=>{
 const response=new Response(new ReadableStream({pull(c){c.error(new Error('fixture failure'));}}));await assert.rejects(readResponseBytes(response),/fixture failure/);assert.equal(response.body.locked,false);
});
