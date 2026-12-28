import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {race} from '../scripts/race.mjs';
import {acceptance} from '../scripts/acceptance.mjs';
const env={OPENAI_API_KEY:'fixture-openai-key',ANTHROPIC_API_KEY:'fixture-anthropic-key',GEMINI_API_KEY:'fixture-gemini-key',DEEPSEEK_API_KEY:'fixture-deepseek-key',GROQ_API_KEY:'fixture-groq-key',SUMAI_CUSTOM_API_KEY:'fixture-custom-key',SUMAI_CUSTOM_ENDPOINT:'https://fixture.example.com/v1/chat/completions',SUMAI_CUSTOM_TRUSTED_HOST:'fixture.example.com'};
const request=(provider,extra={})=>({prompt:'Return 42',targets:[{id:'a',provider,model:'fixture-model'}],allowCloud:provider!=='ollama',maxTokens:64,...extra});
const chat=(message={content:'42'},usage={prompt_tokens:4,completion_tokens:2})=>({choices:[{message,finish_reason:'stop'}],usage});
const gemini=(parts=[{text:'42'}],usage={promptTokenCount:4,candidatesTokenCount:2})=>({candidates:[{content:{parts},finishReason:'STOP'}],usageMetadata:usage});
const anth=(content=[{type:'text',text:'42'}],usage={input_tokens:4,output_tokens:2})=>({content,stop_reason:'end_turn',usage});
const local=(message={content:'42'},count=2)=>({message,done:true,done_reason:'stop',prompt_eval_count:4,eval_count:count});
const mock=payload=>async()=>Response.json(payload);
const run=(p,payload,extra={})=>race(request(p,extra),{env,fetcher:mock(payload)});
for(const [name,provider,payload] of [
 ['multiple OpenAI choices','openai',{choices:[chat().choices[0],chat().choices[0]]}],
 ['multiple Gemini candidates','gemini',{candidates:[gemini().candidates[0],gemini().candidates[0]]}],
 ['wrong OpenAI role','openai',chat({role:'user',content:'42'})],
 ['wrong Gemini role','gemini',{candidates:[{content:{role:'user',parts:[{text:'42'}]},finishReason:'STOP'}]}],
 ['wrong Anthropic role','anthropic',{...anth(),role:'user'}],
 ['wrong Ollama role','ollama',local({role:'system',content:'42'})],
 ['malformed Gemini part','gemini',gemini([{text:'42'},null])],
 ['malformed Anthropic block','anthropic',anth([{type:'text',text:'42'},{type:'text',text:42}])],
 ['malformed tool list','openai',chat({content:'42',tool_calls:{name:'tool'}})],
 ['malformed Ollama tool list','ollama',local({content:'42',tool_calls:'tool'})],
 ])test(name+' cannot qualify',async()=>{const r=await run(provider,payload);assert.equal(r.provisionalTargetId,null);assert.equal(r.results[0].error,'invalid_response_shape');assert.equal(r.review.candidates.length,0);});
for(const [provider,payload] of [
 ['openai',chat(undefined,{prompt_tokens:4,completion_tokens:65})],
 ['deepseek',chat(undefined,{prompt_tokens:4,completion_tokens:65})],
 ['groq',chat(undefined,{prompt_tokens:4,completion_tokens:65})],
 ['custom',chat(undefined,{prompt_tokens:4,completion_tokens:65})],
 ['anthropic',anth(undefined,{input_tokens:4,output_tokens:65})],
 ['gemini',gemini(undefined,{promptTokenCount:4,candidatesTokenCount:2,thoughtsTokenCount:63})],
 ['ollama',local(undefined,65)]
 ])test(`${provider} reported output beyond reservation fails closed`,async()=>{const r=await run(provider,payload);assert.equal(r.results[0].error,'reported_output_limit_exceeded');assert.equal(r.provisionalTargetId,null);if(provider!=='ollama')assert.equal(r.budget.observedEstimatedUsd,null);});
test('exact token boundary remains eligible',async()=>{const r=await run('openai',chat(undefined,{prompt_tokens:4,completion_tokens:64}));assert.equal(r.provisionalTargetId,'a');});
test('unknown token count stays unknown, not a false limit violation',async()=>{const r=await run('openai',chat(undefined,{}));assert.equal(r.provisionalTargetId,'a');assert.equal(r.results[0].usage.outputTokens,null);});
for(const text of ['{"value":"\\u0066ixture-openai-key"}','{"\\u0066ixture-openai-key":42}','{"value":"\\u0066ixture-openai-key","value":"safe"}'])test('escaped known key rejected in standalone JSON: '+text.slice(0,16),async()=>{const r=await run('ollama',local({content:text}));assert.equal(r.results[0].error,'credential_echo');assert.ok(!JSON.stringify(r).includes('ixture-openai-key'));});
test('ordinary escaped JSON remains eligible',async()=>{const r=await run('ollama',local({content:'{"text":"\\u0041\\nB"}'}),{check:{kind:'json'}});assert.equal(r.provisionalTargetId,'a');});
test('fallback proceeds after malformed response with no extra calls',async()=>{let n=0;const r=await race({prompt:'Return 42',targets:[{id:'a',provider:'openai',model:'fixture-model'},{id:'b',provider:'ollama',model:'fixture-model'}],allowCloud:true,mode:'fallback',maxTokens:64},{env,fetcher:async()=>Response.json(++n===1?chat({role:'user',content:'42'}):local())});assert.equal(n,2);assert.equal(r.provisionalTargetId,'b');});
test('real loopback smoke rejects reported output over request limit',async()=>{let n=0;const server=createServer(async(req,res)=>{let body='';for await(const c of req)body+=c;n++;const input=JSON.parse(body);assert.equal(input.options.num_predict,64);res.writeHead(200,{'content-type':'application/json'});res.end(JSON.stringify(local(undefined,65)));});await new Promise(r=>server.listen(0,'127.0.0.1',r));try{const r=await acceptance({provider:'ollama',model:'fixture-model'},{env,execute:true,fetcher:(_url,opt)=>fetch(`http://127.0.0.1:${server.address().port}/`,opt)});assert.equal(n,1);assert.equal(r.status,'fail');assert.equal(r.error,'reported_output_limit_exceeded');}finally{await new Promise(r=>server.close(r));}});
test('large escaped standalone JSON is scanned without recursive traversal',async()=>{const text='{"value":"'+'a'.repeat(90000)+'\\u0066ixture-openai-key"}';const r=await run('ollama',local({content:text}));assert.equal(r.results[0].error,'credential_echo');});
test('escaped standalone JSON string at root is scanned',async()=>{const r=await run('ollama',local({content:'"\\u0066ixture-openai-key"'}));assert.equal(r.results[0].error,'credential_echo');});
test('explicit correct assistant and model roles remain supported',async()=>{for(const [p,body] of [['openai',chat({role:'assistant',content:'42'})],['ollama',local({role:'assistant',content:'42'})],['anthropic',{...anth(),role:'assistant'}],['gemini',{candidates:[{content:{role:'model',parts:[{text:'42'}]},finishReason:'STOP'}]}]]){const r=await run(p,body);assert.equal(r.provisionalTargetId,'a');}});
