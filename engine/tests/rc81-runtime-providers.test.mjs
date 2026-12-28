import test from 'node:test';
import assert from 'node:assert/strict';
import {race,plan,validate} from '../scripts/race.mjs';
import {cloudEndpointAllowed} from '../scripts/cloud-network.mjs';
import {localEndpointAllowed,LMSTUDIO_URL,LLAMACPP_URL,VLLM_URL,OLLAMA_URL} from '../scripts/local-network.mjs';

const env={OPENAI_API_KEY:'fake-openai-123',MISTRAL_API_KEY:'fake-mistral-123',XAI_API_KEY:'fake-xai-123',OPENROUTER_API_KEY:'fake-router-123',SUMAI_MISTRAL_MODEL:'mistral-test',SUMAI_XAI_MODEL:'xai-test',SUMAI_OPENROUTER_MODEL:'router-test',SUMAI_OPENAI_MODEL:'gpt-test',SUMAI_LMSTUDIO_MODEL:'lm-test',SUMAI_LLAMACPP_MODEL:'llama-test',SUMAI_VLLM_MODEL:'vllm-test',SUMAI_OLLAMA_MODEL:'ollama-test'};
const answer=()=>new Response(JSON.stringify({choices:[{message:{content:'ok'},finish_reason:'stop'}]}));
const localAnswer=()=>new Response(JSON.stringify({choices:[{message:{content:'local ok'},finish_reason:'stop'}]}));

test('cloud allowlist covers verified BYOK providers and rejects lookalikes',()=>{
  assert.equal(cloudEndpointAllowed('mistral','https://api.mistral.ai/v1/chat/completions'),true);
  assert.equal(cloudEndpointAllowed('xai','https://api.x.ai/v1/chat/completions'),true);
  assert.equal(cloudEndpointAllowed('openrouter','https://openrouter.ai/api/v1/chat/completions'),true);
  assert.equal(cloudEndpointAllowed('mistral','https://api.mistral.ai/v1/chat/completions?x=1'),false);
  assert.equal(cloudEndpointAllowed('openrouter','https://evil.example/v1/chat/completions'),false);
});

test('local allowlist contains only the fixed loopback interfaces',()=>{
  for(const url of [OLLAMA_URL,LMSTUDIO_URL,LLAMACPP_URL,VLLM_URL])assert.equal(localEndpointAllowed(url),true,url);
  for(const url of ['http://localhost:1234/v1/chat/completions','http://127.0.0.1:1235/v1/chat/completions','http://127.0.0.1:8000/v1/models','https://127.0.0.1:8000/v1/chat/completions'])assert.equal(localEndpointAllowed(url),false,url);
});

test('race plans and dispatches new cloud providers without assuming legacy set',async()=>{
  for(const provider of ['mistral','xai','openrouter']){
    let seen;
    const r=await race({prompt:'hello',providers:[provider],allowCloud:true},{env,fetcher:async(url,options)=>{seen={url,options};return answer();}});
    assert.equal(r.status,'ok',provider);
    assert.equal(r.provisionalTargetId,provider);
    assert.match(seen.url,/^https:\/\//);
  }
  assert.throws(()=>validate({prompt:'hello',providers:['mistral']},env),{code:'cloud_consent_required'});
});

test('new local providers require no cloud consent and are billed as zero cloud calls',async()=>{
  for(const [provider,expected] of [['lmstudio',LMSTUDIO_URL],['llamacpp',LLAMACPP_URL],['vllm',VLLM_URL]]){
    let seenUrl;
    const r=await race({prompt:'hello',providers:[provider],allowCloud:false},{env,fetcher:async url=>{seenUrl=url;return localAnswer();}});
    assert.equal(r.status,'ok',provider);
    assert.equal(seenUrl,expected);
    assert.equal(r.budget.attemptedCloudCalls,0);
    assert.equal(r.budget.plannedCloudCalls,0);
  }
});

test('capability requirements filter targets before routing and fail closed when none qualify',()=>{
  const p=plan({prompt:'hello',providers:['llamacpp','lmstudio','ollama'],allowCloud:false,routing:{policy:'given-order',requirements:{tools:true}}},env);
  assert.deepEqual(p.targets.map(t=>t.provider),['lmstudio','ollama']);
  assert.throws(()=>plan({prompt:'hello',providers:['llamacpp'],allowCloud:false,routing:{requirements:{tools:true}}},env),{code:'no_capable_provider'});
  assert.throws(()=>plan({prompt:'hello',providers:['lmstudio'],allowCloud:false,routing:{requirements:{telepathy:true}}},env),{code:'invalid_routing'});
});

test('local-first ordering recognizes every local provider and cloud fallback remains gated',async()=>{
  const p=plan({prompt:'hello',providers:['openai','vllm','lmstudio'],allowCloud:true,routing:{policy:'local-first'}},env);
  assert.deepEqual(p.targets.map(t=>t.provider),['vllm','lmstudio','openai']);
  const seen=[];
  const r=await race({prompt:'hello',providers:['openai','lmstudio'],allowCloud:true,mode:'fallback',routing:{policy:'local-first'}},{env,fetcher:async url=>{seen.push(url);return localAnswer();}});
  assert.equal(seen.length,1);
  assert.equal(seen[0],LMSTUDIO_URL);
  assert.equal(r.provisionalTargetId,'lmstudio');
});

test('Agensi remains an explicit non-executable boundary in the race runtime',()=>{
  assert.throws(()=>plan({prompt:'hello',providers:['agensi'],allowCloud:false},env),{code:'invalid_providers'});
});
