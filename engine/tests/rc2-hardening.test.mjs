import test from 'node:test';
import assert from 'node:assert/strict';
import {race,resultExitCode} from '../scripts/race.mjs';
import {judgePlan} from '../scripts/judge.mjs';
import {retryAfterSeconds} from '../scripts/review.mjs';
import {verify,validateCheck} from '../scripts/verify.mjs';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
const env={OPENAI_API_KEY:'fixture-openai-secret',ANTHROPIC_API_KEY:'fixture-anthropic-secret'};
const rate={inputUsdPerMillion:1,outputUsdPerMillion:2};
const req=provider=>({prompt:'Return only 42.',targets:[{id:'a',provider,model:'fixture-model'}],allowCloud:true,maxTokens:64,rates:{a:rate}});
const chat=usage=>({choices:[{message:{content:'42'},finish_reason:'stop'}],usage});
const anthropic=usage=>({content:[{type:'text',text:'42'}],stop_reason:'end_turn',usage});
for(const [label,provider,usage,cost] of [
  ['ordinary OpenAI','openai',{prompt_tokens:10,completion_tokens:5,total_tokens:15},20/1e6],
  ['OpenAI total mismatch','openai',{prompt_tokens:10,completion_tokens:5,total_tokens:999},null],
  ['OpenAI cached pricing unknown','openai',{prompt_tokens:10,completion_tokens:5,prompt_tokens_details:{cached_tokens:2}},null],
  ['OpenAI invalid cache count','openai',{prompt_tokens:10,completion_tokens:5,prompt_tokens_details:{cached_tokens:-1}},null],
  ['OpenAI wrong protocol fields','openai',{input_tokens:10,output_tokens:5},null],
  ['ordinary Anthropic','anthropic',{input_tokens:10,output_tokens:5},20/1e6],
  ['Anthropic cache creation','anthropic',{input_tokens:10,output_tokens:5,cache_creation_input_tokens:8},null],
  ['Anthropic cache read','anthropic',{input_tokens:10,output_tokens:5,cache_read_input_tokens:8},null],
  ['Anthropic invalid cache count','anthropic',{input_tokens:10,output_tokens:5,cache_read_input_tokens:-8},null],
  ['Anthropic wrong protocol fields','anthropic',{prompt_tokens:10,completion_tokens:5},null]
])test(label,async()=>{const r=await race(req(provider),{env,fetcher:async()=>Response.json(provider==='anthropic'?anthropic(usage):chat(usage))});assert.equal(r.provisionalTargetId,'a');assert.equal(r.budget.observedEstimatedUsd,cost);});
test('invalid UTF-8 in provider response is rejected',async()=>{const data=Buffer.from(JSON.stringify(chat({})));const offset=data.indexOf('42');data[offset]=0xff;const r=await race(req('openai'),{env,fetcher:async()=>new Response(data)});assert.equal(r.results[0].error,'invalid_json');assert.equal(r.provisionalTargetId,null);});
test('judge cannot count one model twice with different labels',()=>{assert.throws(()=>judgePlan({prompt:'Question',candidates:[{label:'R1',text:'Answer',provider:'openai',model:'a'},{label:'R2',text:'Another',provider:'openai',model:'a'}],judge:{provider:'ollama',model:'b'},approveCandidateTransfer:true},env),/duplicate_judge_model/);});
test('Retry-After rejects impossible dates and inconsistent weekday',()=>{const now=Date.UTC(2026,11,16);assert.equal(retryAfterSeconds('Thu, 16 Dec 2026 00:01:00 GMT',now),null);assert.equal(retryAfterSeconds('Wed, 16 Dec 2026 00:01:00 GMT',now),60);assert.equal(retryAfterSeconds('Tue, 31 Nov 2026 00:01:00 GMT',now),null);});
// Independently specified deterministic references, not live model output or a quality benchmark.
for(const [question,expected,right,wrong] of [['17 × 19',323,'323','313'],['2^16',65536,'65536','65535'],['-7 + 12',5,'5','-5'],['(3/8) as decimal',0.375,'0.375','0.38'],['sum 1..100',5050,'5050','5000']])test('reference arithmetic: '+question,()=>{const check=validateCheck({kind:'number',expected});assert.equal(verify(right,check).passed,true);assert.equal(verify(wrong,check).passed,false);});
test('CLI plan succeeds without network and does not expose prompt',()=>{const p=spawnSync(process.execPath,[fileURLToPath(new URL('../scripts/race.mjs',import.meta.url)),'--plan'],{input:JSON.stringify({prompt:'private fixture',targets:[{id:'local',provider:'ollama',model:'fixture'}]}),encoding:'utf8'});assert.equal(p.status,0);assert.equal(JSON.parse(p.stdout).status,'planned');assert.ok(!p.stdout.includes('private fixture'));});

test('Gemini cached input pricing is not represented as an ordinary estimate',async()=>{const r=await race(req('gemini'),{env:{...env,GEMINI_API_KEY:'fixture-gemini-secret'},fetcher:async()=>Response.json({candidates:[{content:{parts:[{text:'42'}]},finishReason:'STOP'}],usageMetadata:{promptTokenCount:10,candidatesTokenCount:5,totalTokenCount:15,cachedContentTokenCount:8}})});assert.equal(r.budget.observedEstimatedUsd,null);});
test('exit code is nonzero when retrieval succeeds but no response is eligible',async()=>{const r=await race(req('openai'),{env,fetcher:async()=>Response.json({choices:[{message:{content:'42'},finish_reason:'length'}]})});assert.equal(r.status,'ok');assert.equal(resultExitCode(r),2);assert.equal(resultExitCode({status:'planned'}),0);assert.equal(resultExitCode({status:'ok',selectionStatus:'provisional_complete'}),0);});
