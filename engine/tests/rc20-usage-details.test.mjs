import test from 'node:test';
import assert from 'node:assert/strict';
import {race} from '../scripts/race.mjs';
const env={OPENAI_API_KEY:'fixture-openai-key',ANTHROPIC_API_KEY:'fixture-anthropic-key',GEMINI_API_KEY:'fixture-gemini-key',GROQ_API_KEY:'fixture-groq-key'};
const request=provider=>({prompt:'Return 42',targets:[{id:'a',provider,model:'fixture'}],allowCloud:true,maxTokens:64,rates:{a:{inputUsdPerMillion:1,outputUsdPerMillion:2}}});
const base={prompt_tokens:10,completion_tokens:5,total_tokens:15};
const gem={promptTokenCount:10,candidatesTokenCount:5,totalTokenCount:15};
const anth={input_tokens:10,output_tokens:5};
const cases=[
 ['OpenAI text and reasoning','openai',{...base,prompt_tokens_details:{cached_tokens:0,audio_tokens:0},completion_tokens_details:{reasoning_tokens:2,audio_tokens:0}},true],
 ['OpenAI input audio','openai',{...base,prompt_tokens_details:{audio_tokens:2}},false],
 ['OpenAI output audio','openai',{...base,completion_tokens_details:{audio_tokens:2}},false],
 ['OpenAI unsupported detail','openai',{...base,completion_tokens_details:{accepted_prediction_tokens:2}},false],
 ['OpenAI invalid details','openai',{...base,prompt_tokens_details:[]},false],
 ['OpenAI explicit null details','openai',{...base,completion_tokens_details:null},false],
 ['OpenAI invalid reasoning count','openai',{...base,completion_tokens_details:{reasoning_tokens:-1}},false],
 ['OpenAI reasoning exceeds total','openai',{...base,completion_tokens_details:{reasoning_tokens:6}},false],
 ['Groq unknown nonzero detail','groq',{...base,prompt_tokens_details:{other_tokens:1}},false],
 ['Gemini text modality','gemini',{...gem,promptTokensDetails:[{modality:'TEXT',tokenCount:10}],candidatesTokensDetails:[{modality:'TEXT',tokenCount:5}]},true],
 ['Gemini audio modality','gemini',{...gem,promptTokensDetails:[{modality:'AUDIO',tokenCount:3}]},false],
 ['Gemini invalid count','gemini',{...gem,candidatesTokensDetails:[{modality:'TEXT',tokenCount:-1}]},false],
 ['Gemini detail exceeds total','gemini',{...gem,promptTokensDetails:[{modality:'TEXT',tokenCount:11}]},false],
 ['Gemini invalid detail shape','gemini',{...gem,promptTokensDetails:{}},false],
 ['Gemini tool modality usage','gemini',{...gem,toolUsePromptTokensDetails:[{modality:'TEXT',tokenCount:1}]},false],
 ['Anthropic zero tool usage','anthropic',{...anth,server_tool_use:{web_search_requests:0}},true],
 ['Anthropic positive tool usage','anthropic',{...anth,server_tool_use:{web_search_requests:1}},false],
 ['Anthropic invalid tool usage','anthropic',{...anth,server_tool_use:false},false],
 ['Anthropic cache detail contradiction','anthropic',{...anth,cache_creation:{ephemeral_5m_input_tokens:1}},false],
 ['Anthropic zero cache detail','anthropic',{...anth,cache_creation:{ephemeral_5m_input_tokens:0}},true],
];
for(const [name,provider,usage,known] of cases)test(name,async()=>{
 const payload=provider==='gemini'?{candidates:[{content:{parts:[{text:'42'}]},finishReason:'STOP'}],usageMetadata:usage}:provider==='anthropic'?{content:[{type:'text',text:'42'}],stop_reason:'end_turn',usage}:{choices:[{message:{content:'42'},finish_reason:'stop'}],usage};
 const out=await race(request(provider),{env,fetcher:async()=>Response.json(payload)});
 assert.equal(out.provisionalTargetId,'a');assert.equal(out.results[0].usage.accountingComplete,known);assert.equal(out.budget.observedEstimatedUsd,known?20/1e6:null);
});
