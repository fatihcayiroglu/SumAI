// Unified provider capability catalog for BYOK, local, Agensi and hybrid orchestration.
// Capabilities are declared configuration, not inferred model quality. Unknown capabilities
// are treated as unsupported so fallback never sends unsupported options to a provider.
const fail=code=>Object.assign(new Error(code),{code});
const CAPABILITIES=Object.freeze(['streaming','tools','structuredOutput','reasoning','concurrency']);
export const PROVIDER_CAPABILITIES=CAPABILITIES;
const caps=over=>Object.freeze({streaming:false,tools:false,structuredOutput:false,reasoning:false,concurrency:false,...over});

export const PROVIDERS=Object.freeze({
  openai:Object.freeze({id:'openai',kind:'openai',mode:'byok',endpoint:'https://api.openai.com/v1/chat/completions',keyEnv:'OPENAI_API_KEY',modelEnv:'SUMAI_OPENAI_MODEL',capabilities:caps({streaming:true,tools:true,structuredOutput:true,reasoning:true,concurrency:true})}),
  anthropic:Object.freeze({id:'anthropic',kind:'anthropic',mode:'byok',endpoint:'https://api.anthropic.com/v1/messages',keyEnv:'ANTHROPIC_API_KEY',modelEnv:'SUMAI_ANTHROPIC_MODEL',capabilities:caps({streaming:true,tools:true,structuredOutput:true,reasoning:true,concurrency:true})}),
  gemini:Object.freeze({id:'gemini',kind:'gemini',mode:'byok',endpoint:'https://generativelanguage.googleapis.com/v1beta/models/',keyEnv:'GEMINI_API_KEY',modelEnv:'SUMAI_GEMINI_MODEL',capabilities:caps({streaming:true,tools:true,structuredOutput:true,reasoning:true,concurrency:true})}),
  deepseek:Object.freeze({id:'deepseek',kind:'compatible',mode:'byok',endpoint:'https://api.deepseek.com/chat/completions',keyEnv:'DEEPSEEK_API_KEY',modelEnv:'SUMAI_DEEPSEEK_MODEL',capabilities:caps({streaming:true,tools:true,structuredOutput:true,reasoning:true,concurrency:true})}),
  mistral:Object.freeze({id:'mistral',kind:'compatible',mode:'byok',endpoint:'https://api.mistral.ai/v1/chat/completions',keyEnv:'MISTRAL_API_KEY',modelEnv:'SUMAI_MISTRAL_MODEL',capabilities:caps({streaming:true,tools:true,structuredOutput:true,concurrency:true})}),
  xai:Object.freeze({id:'xai',kind:'compatible',mode:'byok',endpoint:'https://api.x.ai/v1/chat/completions',keyEnv:'XAI_API_KEY',modelEnv:'SUMAI_XAI_MODEL',capabilities:caps({streaming:true,tools:true,structuredOutput:true,reasoning:true,concurrency:true})}),
  groq:Object.freeze({id:'groq',kind:'compatible',mode:'byok',endpoint:'https://api.groq.com/openai/v1/chat/completions',keyEnv:'GROQ_API_KEY',modelEnv:'SUMAI_GROQ_MODEL',capabilities:caps({streaming:true,tools:true,structuredOutput:true,concurrency:true})}),
  openrouter:Object.freeze({id:'openrouter',kind:'compatible',mode:'byok',endpoint:'https://openrouter.ai/api/v1/chat/completions',keyEnv:'OPENROUTER_API_KEY',modelEnv:'SUMAI_OPENROUTER_MODEL',capabilities:caps({streaming:true,tools:true,structuredOutput:true,reasoning:true,concurrency:true})}),
  ollama:Object.freeze({id:'ollama',kind:'ollama',mode:'local',endpoint:'http://127.0.0.1:11434/api/chat',keyEnv:null,modelEnv:'SUMAI_OLLAMA_MODEL',capabilities:caps({streaming:true,tools:true,structuredOutput:true,concurrency:true})}),
  lmstudio:Object.freeze({id:'lmstudio',kind:'compatible',mode:'local',endpoint:'http://127.0.0.1:1234/v1/chat/completions',keyEnv:null,modelEnv:'SUMAI_LMSTUDIO_MODEL',capabilities:caps({streaming:true,tools:true,structuredOutput:true})}),
  llamacpp:Object.freeze({id:'llamacpp',kind:'compatible',mode:'local',endpoint:'http://127.0.0.1:8080/v1/chat/completions',keyEnv:null,modelEnv:'SUMAI_LLAMACPP_MODEL',capabilities:caps({streaming:true,structuredOutput:true})}),
  vllm:Object.freeze({id:'vllm',kind:'compatible',mode:'local',endpoint:'http://127.0.0.1:8000/v1/chat/completions',keyEnv:null,modelEnv:'SUMAI_VLLM_MODEL',capabilities:caps({streaming:true,tools:true,structuredOutput:true,concurrency:true})}),
  custom:Object.freeze({id:'custom',kind:'compatible',mode:'byok',endpoint:null,keyEnv:'SUMAI_CUSTOM_API_KEY',modelEnv:'SUMAI_CUSTOM_MODEL',capabilities:caps({streaming:true,tools:true,structuredOutput:true})}),
  agensi:Object.freeze({id:'agensi',kind:'agensi',mode:'agensi',endpoint:null,keyEnv:null,modelEnv:null,capabilities:caps({}),integration:'unverified_boundary'})
});

export const PROVIDER_IDS=Object.freeze(Object.keys(PROVIDERS));
export const EXECUTABLE_PROVIDER_IDS=Object.freeze(PROVIDER_IDS.filter(id=>PROVIDERS[id].mode!=='agensi'));
export const PROVIDER_KEY_ENVS=Object.freeze([...new Set(Object.values(PROVIDERS).map(p=>p.keyEnv).filter(Boolean))]);

export function getProvider(id){
  if(typeof id!=='string'||!Object.hasOwn(PROVIDERS,id))throw fail('invalid_provider');
  return PROVIDERS[id];
}
export function isLocalProvider(id){
  return typeof id==='string'&&Object.hasOwn(PROVIDERS,id)&&PROVIDERS[id].mode==='local';
}
export function providerCatalog(){
  return Object.freeze(Object.keys(PROVIDERS).map(id=>({id,kind:PROVIDERS[id].kind,mode:PROVIDERS[id].mode,capabilities:{...PROVIDERS[id].capabilities}})));
}
export function supports(providerId,capability){
  if(!CAPABILITIES.includes(capability))throw fail('invalid_capability');
  return getProvider(providerId).capabilities[capability]===true;
}
function validateRequirements(requirements){
  if(requirements===undefined)return {};
  if(requirements===null||typeof requirements!=='object'||Array.isArray(requirements))throw fail('invalid_capability_requirements');
  const keys=Reflect.ownKeys(requirements);
  const out={};
  for(const key of keys){
    if(typeof key!=='string'||!CAPABILITIES.includes(key))throw fail('invalid_capability_requirements');
    const d=Object.getOwnPropertyDescriptor(requirements,key);
    if(!d||!Object.hasOwn(d,'value')||d.get||d.set||typeof d.value!=='boolean')throw fail('invalid_capability_requirements');
    if(d.value)out[key]=true;
  }
  return out;
}
// Filter targets to providers that explicitly declare every required capability.
// Preserves caller order; never promotes a provider whose capabilities are unknown.
export function selectCapableTargets(targets,requirements){
  if(!Array.isArray(targets))throw fail('invalid_providers');
  const needed=validateRequirements(requirements);
  const eligible=[],ineligible=[];
  // Read each target's own data fields once; never invoke index or field accessors.
  const data=(o,k)=>{const d=Object.getOwnPropertyDescriptor(o,k);if(d&&!Object.hasOwn(d,'value'))throw fail('invalid_providers');return d?.value;};
  for(let i=0;i<targets.length;i++){
    const target=data(targets,i);
    if(!target||typeof target!=='object')throw fail('invalid_providers');
    const provider=data(target,'provider'),id=data(target,'id');
    if(typeof provider!=='string'||!Object.hasOwn(PROVIDERS,provider))throw fail('invalid_providers');
    const missing=Object.keys(needed).filter(c=>PROVIDERS[provider].capabilities[c]!==true);
    if(missing.length===0)eligible.push(target);
    else ineligible.push({id,provider,missing});
  }
  return {eligible,ineligible,requirements:needed};
}


