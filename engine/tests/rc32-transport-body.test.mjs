import test from 'node:test';
import assert from 'node:assert/strict';
import {Readable} from 'node:stream';
import {EventEmitter} from 'node:events';
import {transportBody,TRANSPORT_QUEUE_BYTES} from '../scripts/transport-body.mjs';
import {readResponseBytes,MAX_RESPONSE_BYTES} from '../scripts/response-body.mjs';
import {cloudFetch} from '../scripts/cloud-network.mjs';
import {localFetch,OLLAMA_URL} from '../scripts/local-network.mjs';
import {customFetch} from '../scripts/network.mjs';
const tick=()=>new Promise(r=>setImmediate(r));
function source({count=128,size=8192,highWaterMark=8192}={}){
  let produced=0;
  const incoming=new Readable({highWaterMark,read(){if(produced===count)this.push(null);else{produced++;this.push(Buffer.alloc(size,produced%256));}}});
  incoming.statusCode=200;incoming.headers={};
  return {incoming,produced:()=>produced,count,size};
}
function sendFor(incoming){return (_url,_opts,cb)=>{const req=new EventEmitter();req.end=()=>cb(incoming);return req;};}
const opts=()=>({headers:{},body:'{}',signal:AbortSignal.timeout(5000)});
const transports={cloud:s=>cloudFetch('openai','https://api.openai.com/v1/chat/completions',opts(),{send:sendFor(s)}),local:s=>localFetch(OLLAMA_URL,opts(),{send:sendFor(s)}),custom:s=>customFetch('https://fixture.example.com/v1/chat/completions',opts(),{resolve:async()=>[{address:'93.184.216.34',family:4}],send:sendFor(s)})};
test('fixed byte-based queue threshold is 16 KiB',()=>assert.equal(TRANSPORT_QUEUE_BYTES,16384));
for(const [name,transport] of Object.entries(transports)){
 test(`${name} pauses producer with a slow consumer and resumes without data loss`,async()=>{
   const f=source();const r=await transport(f.incoming);await tick();await tick();
   assert.ok(f.produced()*f.size<=TRANSPORT_QUEUE_BYTES+f.incoming.readableHighWaterMark+2*f.size,`produced ${f.produced()}`);
   assert.ok(f.produced()<f.count);const buf=await readResponseBytes(r);assert.equal(buf.length,f.count*f.size);
   for(let i=0;i<f.count;i++){assert.equal(buf[i*f.size],(i+1)%256);assert.equal(buf[(i+1)*f.size-1],(i+1)%256);}
 });
 test(`${name} cancellation destroys upstream stream`,async()=>{
   const f=source();const r=await transport(f.incoming);const closed=new Promise(resolve=>f.incoming.once('close',resolve));await r.body.cancel();await closed;assert.ok(f.incoming.destroyed);assert.ok(f.produced()<f.count);
 });
 test(`${name} stream error remains observable after headers`,async()=>{
   const incoming=new Readable({read(){this.destroy(new Error('fixture interruption'));}});incoming.statusCode=200;incoming.headers={};const r=await transport(incoming);await assert.rejects(readResponseBytes(r),/fixture interruption/);
 });
}
test('explicit queue does not inherit large upstream highWaterMark',async()=>{
 const f=source({count:1024,size:8192,highWaterMark:262144});const body=transportBody(f.incoming);await tick();await tick();assert.ok(f.produced()*f.size<=TRANSPORT_QUEUE_BYTES+f.incoming.readableHighWaterMark+2*f.size);await body.cancel();
});
test('single large chunk is still rejected by the application body limit',async()=>{
 const incoming=Readable.from([Buffer.alloc(MAX_RESPONSE_BYTES+1)]);await assert.rejects(readResponseBytes({body:transportBody(incoming)}),{code:'response_too_large'});
});
