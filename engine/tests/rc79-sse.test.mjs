import test from 'node:test';
import assert from 'node:assert/strict';
import {Readable} from 'node:stream';
import {parseProviderBytes,parseProviderStream} from '../scripts/sse.mjs';

const sse=(...lines)=>lines.join('\n');
const openaiOk='data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n';
const assertCode=(fn,code)=>assert.rejects(async()=>fn(),e=>e&&e.code===code,code);

test('openai compatible stream accepts ordered events ending once at DONE',()=>{
  const r=parseProviderBytes(Buffer.from(openaiOk),{protocol:'openai'});
  assert.equal(r.terminated,true);assert.equal(r.eventCount,2);assert.equal(r.events.length,1);assert.equal(r.events[0].choices[0].delta.content,'hi');
});
test('openai stream rejects content after DONE',()=>assertCode(()=>parseProviderBytes(Buffer.from(openaiOk+'data: {"late":true}\n\n'),{protocol:'compatible'}),'trailing_content'));
test('openai stream rejects duplicate DONE',()=>assertCode(()=>parseProviderBytes(Buffer.from(openaiOk+'data: [DONE]\n\n'),{protocol:'openai'}),'duplicate_termination'));
test('openai stream rejects missing DONE',()=>assertCode(()=>parseProviderBytes(Buffer.from('data: {"choices":[]}\n\n'),{protocol:'openai'}),'missing_termination'));
test('malformed event JSON and SSE fields are rejected',async()=>{
  await assertCode(()=>parseProviderBytes(Buffer.from('data: {bad}\n\ndata: [DONE]\n\n'),{protocol:'openai'}),'invalid_event_json');
  await assertCode(()=>parseProviderBytes(Buffer.from('wat: value\n\ndata: [DONE]\n\n'),{protocol:'openai'}),'malformed_sse_field');
  await assertCode(()=>parseProviderBytes(Buffer.from('data: {"x":1}'),{protocol:'openai'}),'truncated_sse_event');
});
test('anthropic stream requires one message_stop and rejects trailing events',()=>{
  const ok='event: message_start\ndata: {"type":"message_start"}\n\nevent: message_stop\ndata: {"type":"message_stop"}\n\n';
  const r=parseProviderBytes(Buffer.from(ok),{protocol:'anthropic'});assert.equal(r.events.length,2);assert.equal(r.terminated,true);
  assertCode(()=>parseProviderBytes(Buffer.from(ok+'event: message_delta\ndata: {"type":"message_delta"}\n\n'),{protocol:'anthropic'}),'trailing_content');
  assertCode(()=>parseProviderBytes(Buffer.from(ok+'event: message_stop\ndata: {"type":"message_stop"}\n\n'),{protocol:'anthropic'}),'duplicate_termination');
  assertCode(()=>parseProviderBytes(Buffer.from('event: message_start\ndata: {"type":"message_start"}\n\n'),{protocol:'anthropic'}),'missing_termination');
});
test('anthropic event/data type mismatch is rejected',()=>assertCode(()=>parseProviderBytes(Buffer.from('event: message_delta\ndata: {"type":"message_start"}\n\n'),{protocol:'anthropic'}),'event_type_mismatch'));
test('gemini stream terminates only on a real finishReason',()=>{
  const ok='data: {"candidates":[{"content":{"parts":[{"text":"hi"}]}}]}\n\ndata: {"candidates":[{"finishReason":"STOP"}]}\n\n';
  const r=parseProviderBytes(Buffer.from(ok),{protocol:'gemini'});assert.equal(r.terminated,true);assert.equal(r.events.length,2);
  assertCode(()=>parseProviderBytes(Buffer.from(ok+'data: {"candidates":[{"finishReason":"STOP"}]}\n\n'),{protocol:'gemini'}),'duplicate_termination');
  assertCode(()=>parseProviderBytes(Buffer.from(ok+'data: {"candidates":[]}\n\n'),{protocol:'gemini'}),'trailing_content');
  assertCode(()=>parseProviderBytes(Buffer.from('data: {"candidates":[]}\n\n'),{protocol:'gemini'}),'missing_termination');
});
test('ollama newline-delimited JSON requires one done true and no trailing line',()=>{
  const ok='{"message":{"content":"hi"},"done":false}\n{"message":{"content":""},"done":true}\n';
  const r=parseProviderBytes(Buffer.from(ok),{protocol:'ollama'});assert.equal(r.events.length,2);assert.equal(r.terminated,true);
  assertCode(()=>parseProviderBytes(Buffer.from(ok+'{"done":true}\n'),{protocol:'ollama'}),'trailing_content');
  assertCode(()=>parseProviderBytes(Buffer.from('{"done":false}\n'),{protocol:'ollama'}),'missing_termination');
  assertCode(()=>parseProviderBytes(Buffer.from('not-json\n'),{protocol:'ollama'}),'invalid_event_json');
});
test('incomplete and invalid UTF-8 sequences are rejected',async()=>{
  const base=Buffer.from('data: {"text":"ok"}\n\ndata: [DONE]\n\n','utf8');
  const incomplete=Buffer.concat([Buffer.from('data: {"text":"','utf8'),Buffer.from([0xF0,0x9F,0x98])]);
  await assertCode(()=>parseProviderBytes(incomplete,{protocol:'openai'}),'incomplete_utf8');
  await assertCode(()=>parseProviderBytes(Buffer.concat([base.subarray(0,10),Buffer.from([0xff]),base.subarray(10)]),{protocol:'openai'}),'invalid_utf8');
});
test('async streams handle split UTF-8 and CRLF across chunks',async()=>{
  const bytes=Buffer.from('data: {"text":"merhaba 😀"}\r\n\r\ndata: [DONE]\r\n\r\n');
  const chunks=[];for(let i=0;i<bytes.length;i+=3)chunks.push(bytes.subarray(i,i+3));
  const r=await parseProviderStream(Readable.from(chunks),{protocol:'openai'});
  assert.equal(r.events[0].text,'merhaba 😀');
});
test('stream parser enforces byte, event and count bounds',async()=>{
  await assertCode(()=>parseProviderBytes(Buffer.from(openaiOk),{protocol:'openai',maxBytes:5}),'stream_too_large');
  await assertCode(()=>parseProviderBytes(Buffer.from('data: '+JSON.stringify({x:'a'.repeat(50)})+'\n\ndata: [DONE]\n\n'),{protocol:'openai',maxEventBytes:20}),'event_too_large');
  await assertCode(()=>parseProviderBytes(Buffer.from('data: {"x":1}\n\ndata: {"x":2}\n\ndata: [DONE]\n\n'),{protocol:'openai',maxEvents:2}),'too_many_events');
  await assertCode(()=>parseProviderBytes(Buffer.alloc(0),{protocol:'openai'}),'empty_stream');
  await assertCode(()=>parseProviderBytes(Buffer.from(openaiOk),{protocol:'other'}),'invalid_protocol');
});
test('cancelled stream is rejected before parsing',async()=>{
  const c=new AbortController();c.abort();
  await assertCode(()=>parseProviderBytes(Buffer.from(openaiOk),{protocol:'openai',signal:c.signal}),'cancelled');
});

