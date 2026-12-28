import test from 'node:test';
import assert from 'node:assert/strict';
import {PROVIDERS,PROVIDER_CAPABILITIES,getProvider,providerCatalog,supports,selectCapableTargets} from '../scripts/providers.mjs';

test('catalog covers BYOK, local and Agensi boundaries',()=>{
  const modes=new Set(providerCatalog().map(p=>p.mode));
  for(const mode of ['byok','local','agensi'])assert.equal(modes.has(mode),true,mode);
  for(const id of ['openai','anthropic','gemini','deepseek','mistral','xai','groq','openrouter','ollama','lmstudio','llamacpp','vllm','custom','agensi']){
    assert.equal(getProvider(id).id,id);
  }
  assert.equal(PROVIDERS.ollama.mode,'local');
  assert.equal(PROVIDERS.openai.mode,'byok');
  assert.equal(PROVIDERS.agensi.integration,'unverified_boundary');
  assert.deepEqual(PROVIDERS.agensi.capabilities,{streaming:false,tools:false,structuredOutput:false,reasoning:false,concurrency:false});
});

test('capabilities are explicit and unknown providers or capabilities fail closed',()=>{
  assert.equal(supports('openai','streaming'),true);
  assert.equal(supports('llamacpp','tools'),false);
  assert.equal(supports('ollama','concurrency'),true);
  assert.throws(()=>supports('openai','telepathy'),{code:'invalid_capability'});
  assert.throws(()=>getProvider('__proto__'),{code:'invalid_provider'});
  assert.throws(()=>getProvider('nope'),{code:'invalid_provider'});
  for(const id of Object.keys(PROVIDERS))for(const cap of PROVIDER_CAPABILITIES)assert.equal(typeof PROVIDERS[id].capabilities[cap],'boolean',id+'/'+cap);
});

test('capability-aware selection filters safely and preserves order',()=>{
  const targets=[
    {id:'a',provider:'llamacpp'},
    {id:'b',provider:'openai'},
    {id:'c',provider:'ollama'},
    {id:'d',provider:'agensi'}
  ];
  const r=selectCapableTargets(targets,{tools:true,streaming:true});
  assert.deepEqual(r.eligible.map(t=>t.id),['b','c']);
  assert.deepEqual(r.ineligible.map(t=>t.id),['a','d']);
  assert.deepEqual(r.ineligible[0].missing,['tools']);
  assert.deepEqual(r.eligible.map(t=>t.id),targets.filter(t=>r.eligible.includes(t)).map(t=>t.id));
  const none=selectCapableTargets(targets,{reasoning:true});
  assert.deepEqual(none.eligible.map(t=>t.id),['b']);
});

test('invalid requirements or targets are rejected without invoking getters',()=>{
  const targets=[{id:'a',provider:'openai'}];
  for(const bad of ['tools',[],{unknown:true},{streaming:'yes'},null])assert.throws(()=>selectCapableTargets(targets,bad),{code:'invalid_capability_requirements'});
  let touched=0;
  const req={};Object.defineProperty(req,'tools',{enumerable:true,get(){touched++;return true;}});
  assert.throws(()=>selectCapableTargets(targets,req),{code:'invalid_capability_requirements'});
  assert.equal(touched,0);
  assert.throws(()=>selectCapableTargets([{id:'a',provider:'missing'}],{}),{code:'invalid_providers'});
  assert.throws(()=>selectCapableTargets('x',{}),{code:'invalid_providers'});
});
