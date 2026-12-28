import test from 'node:test';
import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import {Readable} from 'node:stream';
import {customFetch} from '../scripts/network.mjs';
const canonical='https://fixture.example.com/v1/chat/completions';
const opts={headers:{Authorization:'Bearer synthetic-key'},body:'{}',signal:AbortSignal.timeout(5000)};
for(const [name,url] of [
  ['explicit default port','https://fixture.example.com:443/v1/chat/completions'],
  ['uppercase host','https://FIXTURE.example.com/v1/chat/completions'],
  ['uppercase scheme','HTTPS://fixture.example.com/v1/chat/completions'],
  ['dot segment','https://fixture.example.com/unused/../v1/chat/completions'],
  ['encoded dot segment','https://fixture.example.com/unused/%2e%2e/v1/chat/completions'],
  ['leading whitespace',' '+canonical],
  ['trailing newline',canonical+'\n'],
  ['empty query',canonical+'?'],
  ['empty fragment',canonical+'#'],
  ['IP literal','https://93.184.216.34/v1/chat/completions'],
  ['reserved hostname','https://api.internal/v1/chat/completions'],
  ['URL object',new URL(canonical)],
  ['malformed input','not a URL']
])test('custom transport rejects '+name+' before DNS',async()=>{
  let resolves=0,sends=0;
  await assert.rejects(customFetch(url,opts,{resolve:async()=>{resolves++;return [{address:'93.184.216.34',family:4}];},send:()=>{sends++;}}),{code:'unsafe_custom_address'});
  assert.equal(resolves,0);assert.equal(sends,0);
});
test('canonical custom transport explicitly enforces TLS 1.2 and retains pinned lookup',async()=>{
  let requests=0;
  const r=await customFetch(canonical,opts,{resolve:async()=>[{address:'93.184.216.34',family:4}],send:(url,o,cb)=>{
    requests++;assert.equal(url.href,canonical);assert.equal(o.minVersion,'TLSv1.2');assert.equal(o.rejectUnauthorized,true);assert.equal(o.agent,false);assert.equal(o.autoSelectFamily,false);
    o.lookup(url.hostname,{},(err,address,family)=>{assert.ifError(err);assert.equal(address,'93.184.216.34');assert.equal(family,4);});
    const req=new EventEmitter();req.end=()=>{const incoming=Readable.from([Buffer.from('{}')]);incoming.statusCode=200;incoming.headers={};cb(incoming);};return req;
  }});
  assert.equal(requests,1);assert.equal(await new Response(r.body).text(),'{}');
});
