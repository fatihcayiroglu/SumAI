import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer,request,Agent} from 'node:http';
import {EventEmitter} from 'node:events';
import {Readable} from 'node:stream';
import {localFetch,OLLAMA_URL} from '../scripts/local-network.mjs';
import {race} from '../scripts/race.mjs';
import {failureCategory} from '../scripts/review.mjs';
const opts=()=>({headers:{'Content-Type':'application/json'},body:'{}',signal:AbortSignal.timeout(5000)});
function fake(status,headers={},inspect=()=>{}){return (url,options,cb)=>{inspect(url,options);const req=new EventEmitter();req.end=()=>{const response=Readable.from([Buffer.from('{}')]);response.statusCode=status;response.headers=headers;cb(response);};return req;};}
test('local transport uses fixed numeric loopback and explicit direct agent',async()=>{const r=await localFetch(OLLAMA_URL,opts(),{send:fake(200,{},(url,o)=>{assert.equal(url.href,OLLAMA_URL);assert.ok(o.agent instanceof Agent);assert.equal(o.agent.options.keepAlive,false);assert.equal(o.agent.options.proxyEnv,undefined);assert.equal(o.family,4);assert.equal(o.headers['Accept-Encoding'],'identity');assert.equal(o.headers.Authorization,undefined);})});assert.equal(await new Response(r.body).text(),'{}');});
for(const url of ['http://localhost:11434/api/chat','http://127.0.0.1:11435/api/chat','http://127.0.0.1:11434/api/chat?x=1','https://127.0.0.1:11434/api/chat','http://127.0.0.1:11434/api/generate'])test('reject alternate endpoint '+url,async()=>{await assert.rejects(localFetch(url,opts(),{send:()=>assert.fail('dispatch')}),{code:'unsafe_local_response'});});
test('redirect never followed',async()=>{let n=0;await assert.rejects(localFetch(OLLAMA_URL,opts(),{send:fake(302,{location:'https://example.org/'},()=>n++)}),{code:'unsafe_local_response'});assert.equal(n,1);});
test('compressed response refused',async()=>{await assert.rejects(localFetch(OLLAMA_URL,opts(),{send:fake(200,{'content-encoding':'gzip'})}),{code:'unsafe_local_response'});});
test('invalid header refused',async()=>{await assert.rejects(localFetch(OLLAMA_URL,opts(),{send:fake(200,{'bad header':'x'})}),{code:'unsafe_local_response'});});
test('non-success status preserved for diagnostics',async()=>{const r=await localFetch(OLLAMA_URL,opts(),{send:fake(429,{'retry-after':'5'})});assert.equal(r.ok,false);assert.equal(r.status,429);assert.equal(r.headers.get('retry-after'),'5');await r.body.cancel();});
test('pre-aborted request never dispatches',async()=>{const c=new AbortController();c.abort();await assert.rejects(localFetch(OLLAMA_URL,{...opts(),signal:c.signal},{send:()=>assert.fail('dispatch')}));});
test('security rejection category',()=>assert.equal(failureCategory('unsafe_local_response'),'security_rejection'));
async function fixture(handler,fn){const s=createServer(handler);await new Promise((r,j)=>{s.once('error',j);s.listen(0,'127.0.0.1',r);});try{const send=(_url,o,cb)=>request(new URL(`http://127.0.0.1:${s.address().port}/api/chat`),o,cb);await fn(send);}finally{s.closeAllConnections();await new Promise(r=>s.close(r));}}
test('real loopback transport runs through race and preserves UTF-8',()=>fixture(async(req,res)=>{let body='';for await(const c of req)body+=c;assert.equal(JSON.parse(body).messages[0].content,'Türkçe');assert.equal(req.headers['accept-encoding'],'identity');res.end(JSON.stringify({message:{content:'Merhaba 🐺'},done:true,done_reason:'stop'}));},async send=>{const r=await race({prompt:'Türkçe',providers:['ollama']},{env:{SUMAI_OLLAMA_MODEL:'fixture'},fetcher:(url,o)=>localFetch(url,o,{send})});assert.equal(r.provisionalTargetId,'ollama');assert.equal(r.results[0].text,'Merhaba 🐺');assert.equal(r.budget.attemptedCloudCalls,0);}));
test('real stalled loopback request times out',()=>fixture((_req,_res)=>{},async send=>{const r=await race({prompt:'fixture',providers:['ollama'],timeoutMs:100},{env:{SUMAI_OLLAMA_MODEL:'fixture'},fetcher:(url,o)=>localFetch(url,o,{send})});assert.equal(r.results[0].error,'timeout');}));
