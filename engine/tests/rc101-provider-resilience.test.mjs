import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer,request} from 'node:http';
import {performance} from 'node:perf_hooks';
import {race} from '../scripts/race.mjs';
import {executeWithRetry,validateRetry} from '../scripts/resilience.mjs';
import {readResponseBytes} from '../scripts/response-body.mjs';
import {localFetch} from '../scripts/local-network.mjs';
import {buildTrace} from '../scripts/trace-export.mjs';

const env={OPENAI_API_KEY:'fixture-secret-not-real',GROQ_API_KEY:'fixture-groq-not-real',SUMAI_OLLAMA_MODEL:'fixture'};
const retry={maxAttempts:2,baseDelayMs:0,maxDelayMs:1000,jitterRatio:0};
const cloud={prompt:'fixture',allowCloud:true,targets:[{id:'a',provider:'openai',model:'fixture'}],maxCloudCalls:2,retry};
const local={prompt:'fixture',providers:['ollama'],retry};
const good=()=>Response.json({choices:[{message:{content:'42'},finish_reason:'stop'}]});
const failure=(status=429,header=null)=>new Response('discard',{status,headers:header===null?{}:{'retry-after':header}});
const run=async(fetcher,input=cloud,options={})=>race(input,{env,fetcher,...options});

for(const hint of ['604801','99999999999999999999','-1','1.5','1, 2','bad date','Thu, 16 Dec 2026 00:01:00 GMT','fixture-secret-not-real']){
  test('unusable Retry-After suppresses approved retries: '+hint,async()=>{
    let calls=0,sleeps=0;
    const r=await run(()=>{calls++;return failure(429,hint);},cloud,{sleepFn:async()=>{sleeps++;}});
    assert.equal(calls,1);assert.equal(sleeps,0);assert.equal(r.results[0].retryAfterStatus,'unusable');
    assert.equal(r.results[0].retryAfterSeconds,null);assert.equal(r.budget.attemptedCloudCalls,1);
    assert.ok(!JSON.stringify(r).includes(env.OPENAI_API_KEY));
  });
}
test('valid hint within approved delay ceiling is applied without widening reservation',async()=>{
  let calls=0;const delays=[];
  const r=await run(()=>++calls===1?failure(503,'1'):good(),cloud,{sleepFn:async n=>{delays.push(n);}});
  assert.deepEqual(delays,[1000]);assert.equal(r.results[0].attempts,2);
  assert.equal(r.budget.plannedCloudCalls,2);assert.equal(r.budget.attemptedCloudCalls,2);
  assert.equal(r.budget.observedEstimatedUsd,null);
});
test('valid hint beyond approved delay ceiling stops without sleeping',async()=>{
  let calls=0;
  const r=await run(()=>{calls++;return failure(503,'2');},cloud,{sleepFn:()=>assert.fail('sleep')});
  assert.equal(calls,1);assert.equal(r.results[0].retryAfterStatus,'valid');assert.equal(r.results[0].retryAfterSeconds,2);
});
test('valid hint beyond monotonic deadline stops without sleeping',async()=>{
  const r=await run(()=>failure(503,'1'),{...cloud,timeoutMs:500},{sleepFn:()=>assert.fail('sleep')});
  assert.equal(r.results[0].attempts,1);assert.equal(r.results[0].retryAfterStatus,'valid');
});
test('absent header preserves explicitly approved backoff',async()=>{
  let calls=0;const delays=[];
  const r=await run(()=>{calls++;return failure(503);},cloud,{sleepFn:async n=>{delays.push(n);}});
  assert.equal(calls,2);assert.deepEqual(delays,[0]);assert.equal(r.results[0].retryAfterStatus,'absent');
});
test('unreadable header interface disposes body and prohibits retry',async()=>{
  let cancelled=0,calls=0;
  const r=await run(()=>{calls++;return {ok:false,status:503,headers:{get(){throw Error('fixture');}},body:new ReadableStream({cancel(){cancelled++;}})}});
  assert.equal(calls,1);assert.equal(cancelled,1);assert.equal(r.results[0].retryAfterStatus,'unusable');
});
test('a transport exception cannot forge a retryable HTTP status',async()=>{
  let calls=0;
  const r=await run(()=>{calls++;throw Object.assign(Error('fixture'),{code:'http_503'});});
  assert.equal(calls,1);assert.equal(r.results[0].error,'request_failed');assert.equal(r.results[0].retryAfterSeconds,null);
});
for(const [ok,status] of [[true,503],[false,200],[true,undefined]]){
  test('contradictory HTTP envelope rejected and disposed '+ok+'/'+status,async()=>{
    let cancelled=0;
    const r=await run(()=>({ok,status,body:new ReadableStream({cancel(){cancelled++;}})}));
    assert.equal(cancelled,1);assert.equal(r.results[0].error,'invalid_response_shape');assert.equal(r.provisionalTargetId,null);
  });
}
test('429 opens configured circuit before backoff, skips same provider and preserves independent provider',async()=>{
  const seen=[];
  const input={...cloud,targets:[cloud.targets[0],{id:'b',provider:'openai',model:'second'},{id:'c',provider:'groq',model:'third'}],maxCloudCalls:6,maxConcurrency:1,circuitBreaker:{failureThreshold:6}};
  const r=await run((url,o)=>{seen.push(JSON.parse(o.body).model);return url.includes('openai.com')?failure(429,'0'):good();},input,{sleepFn:()=>assert.fail('sleep')});
  assert.deepEqual(seen,['fixture','third']);assert.equal(r.results[0].attempts,1);assert.equal(r.results[1].reason,'circuit_open');
  assert.equal(r.provisionalTargetId,'c');assert.deepEqual(r.circuit.states,[{provider:'openai',failures:1,open:true}]);
});
test('intermediate 503 attempts count toward configured circuit threshold',async()=>{
  let calls=0;
  const r=await run(()=>{calls++;return failure(503);},{...cloud,retry:{...retry,maxAttempts:3},maxCloudCalls:3,circuitBreaker:{failureThreshold:2}},{sleepFn:async()=>{}});
  assert.equal(calls,2);assert.equal(r.results[0].attempts,2);assert.deepEqual(r.circuit.states,[{provider:'openai',failures:2,open:true}]);
});
test('successful retry does not erase previously counted failure',async()=>{
  let calls=0;
  const r=await run(()=>++calls===1?failure(503):good(),{...cloud,circuitBreaker:{failureThreshold:2}},{sleepFn:async()=>{}});
  assert.equal(r.results[0].status,'ok');assert.deepEqual(r.circuit.states,[{provider:'openai',failures:1,open:false}]);
});
test('already expired retry gate cannot dispatch the first attempt',async()=>{
  const out=await executeWithRetry({policy:validateRetry(retry,1),deadlineAt:10,now:()=>10,attempt:()=>assert.fail('dispatch')});
  assert.equal(out.attempts,0);assert.equal(out.reason,'deadline_exceeded');
});
test('retry admission is rechecked after sleep without counting a skipped call',async()=>{
  let allowed=true;
  const out=await executeWithRetry({policy:validateRetry(retry,1),canAttempt:()=>allowed,attempt:async n=>{assert.equal(n,1);return {status:'error',errorCategory:'provider_server_error'};},sleepFn:async()=>{allowed=false;}});
  assert.equal(out.attempts,1);assert.equal(out.reason,'circuit_open');
});
test('wall clock injection cannot extend retry elapsed-time budget',async()=>{
  // The validation clock is unrelated to real elapsed execution time.
  let calls=0;
  const r=await run(()=>{calls++;return failure(503);},{...cloud,timeoutMs:100},{now:()=>0,sleepFn:async()=>{await new Promise(r=>setTimeout(r,140));}});
  assert.equal(calls,1);assert.equal(r.results[0].attempts,1);
});
test('late synchronous response cannot beat delayed timer callback',async()=>{
  const r=await run(()=>{const until=performance.now()+125;while(performance.now()<until){}return good();},{...cloud,timeoutMs:100});
  assert.equal(r.results[0].error,'timeout');assert.equal(r.provisionalTargetId,null);
});
test('empty-chunk flood rejects and releases reader instead of running forever',async()=>{
  let cancelled=false;
  const body=new ReadableStream({pull(c){c.enqueue(new Uint8Array(0));},cancel(){cancelled=true;}});
  await assert.rejects(readResponseBytes({body}),{code:'invalid_json'});
  assert.equal(cancelled,true);assert.equal(body.locked,false);
});
test('dense nonempty chunks yield to cancellation',async()=>{
  const controller=new AbortController();let cancelled=false,seen=0;
  const body=new ReadableStream({pull(c){seen++;c.enqueue(Uint8Array.of(1));},cancel(){cancelled=true;}});
  setImmediate(()=>controller.abort());
  await assert.rejects(readResponseBytes({body},controller.signal),{name:'AbortError'});
  assert.ok(seen<4096);assert.equal(cancelled,true);assert.equal(body.locked,false);
});
test('redacted trace contains closed-enum hint status, not untrusted header strings',async()=>{
  const report=await run(()=>failure(429,'fixture-secret-not-real'));
  const t=buildTrace(report,{optIn:true,env});
  assert.equal(t.results[0].retryAfterStatus,'unusable');assert.equal(t.results[0].retryAfterSeconds,null);
  assert.ok(!JSON.stringify(t).includes(env.OPENAI_API_KEY));
  report.results[0].retryAfterStatus=env.OPENAI_API_KEY;report.results[0].retryAfterSeconds=1;
  const rejected=buildTrace(report,{optIn:true,env});
  assert.equal(rejected.results[0].retryAfterStatus,null);assert.equal(rejected.results[0].retryAfterSeconds,null);
});
async function fixture(handler,fn){
  const server=createServer(handler);
  await new Promise((resolve,reject)=>{server.once('error',reject);server.listen(0,'127.0.0.1',resolve);});
  const send=(_url,o,cb)=>request(new URL('http://127.0.0.1:'+server.address().port+'/api/chat'),o,cb);
  try{return await fn((url,o)=>localFetch(url,o,{send}));}
  finally{server.closeAllConnections();await new Promise(resolve=>server.close(resolve));}
}
test('real native loopback duplicate Retry-After cannot silently select first header',async()=>{
  let calls=0;
  await fixture((_req,res)=>{calls++;res.writeHead(429,['Retry-After','0','Retry-After','60']);res.end('discard');},async fetcher=>{
    const r=await run(fetcher,local,{sleepFn:()=>assert.fail('sleep')});
    assert.equal(calls,1);assert.equal(r.results[0].retryAfterStatus,'unusable');assert.equal(r.results[0].error,'http_429');
  });
});
test('real loopback retry after 503 remains local-only and recovers complete response',async()=>{
  let calls=0;
  await fixture((_req,res)=>{if(++calls===1){res.writeHead(503,{'Retry-After':'0'});res.end('discard');}else res.end(JSON.stringify({message:{content:'42'},done:true,done_reason:'stop'}));},async fetcher=>{
    const r=await run(fetcher,local);
    assert.equal(calls,2);assert.equal(r.provisionalTargetId,'ollama');assert.equal(r.results[0].attempts,2);assert.equal(r.budget.attemptedCloudCalls,0);
  });
});
test('real loopback incomplete HTTP body never becomes a candidate',async()=>{
  await fixture((_req,res)=>{
    const prefix='{"message":{"content":"42"},"done":true,"done_reason":"stop"}';
    res.writeHead(200,{'Content-Length':String(Buffer.byteLength(prefix)+50),'Connection':'close'});
    res.end(prefix);
  },async fetcher=>{
    const r=await run(fetcher,{prompt:'fixture',providers:['ollama'],timeoutMs:500});
    assert.equal(r.results[0].status,'error');assert.equal(r.provisionalTargetId,null);
  });
});
