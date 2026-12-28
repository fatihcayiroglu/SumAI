import {pathToFileURL} from 'node:url';
import {customEndpoint} from './custom.mjs';
import {snapshotEnv} from './request-data.mjs';
import {PROVIDERS as PROVIDER_CATALOG,EXECUTABLE_PROVIDER_IDS} from './providers.mjs';
import {isMainModule} from './main-module.mjs';
// Legacy support diagnostic surface intentionally stays at seven providers for compatibility.
// Newer catalog providers are exposed through providerCatalog(), not this stable diagnostic shape.
const DIAGNOSTIC_PROVIDER_IDS=Object.freeze(['openai','anthropic','gemini','deepseek','groq','ollama','custom']);
const providers=Object.fromEntries(DIAGNOSTIC_PROVIDER_IDS.map(id=>[id,[PROVIDER_CATALOG[id].keyEnv,PROVIDER_CATALOG[id].modelEnv]]));
export function doctor(env=process.env,version=process.versions.node){
  env=snapshotEnv(env);
  const runtimeSupported=/^\d+\./.test(version)&&Number(version.split('.')[0])>=22;
  const keys=Object.values(providers).map(([k])=>k&&env[k]).filter(k=>typeof k==='string'&&k.length);
  return {status:runtimeSupported?'checked':'unsupported_runtime',runtimeSupported,providers:Object.entries(providers).map(([provider,[key,model]])=>{
    const v=key?env[key]:null,m=env[model];
    const credential=key?(v===undefined||v===''?'missing':typeof v==='string'&&v.length<=8192&&!/[^\x21-\x7e]/.test(v)?'configured':'invalid'):'not_required';
    const validModel=typeof m==='string'&&/^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$/.test(m)&&!m.includes('..')&&(provider!=='gemini'||/^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$/.test(m))&&!keys.some(k=>m.includes(k));
    const modelStatus=m===undefined||m===''?'missing':validModel?'configured':'invalid';
    let endpoint='not_required';if(provider==='custom'){try{const url=customEndpoint(env);endpoint=keys.some(k=>url.includes(k))?'invalid':'configured';}catch{endpoint='missing_or_invalid';}}
    const uniqueKey=provider!=='custom'||!Object.entries(providers).some(([id,[k]])=>id!=='custom'&&k&&v&&env[k]===v);
    const legacyTargetId=keys.some(k=>provider.includes(k))?'blocked':'allowed';
    return {provider,credential:uniqueKey?credential:'reused',model:modelStatus,legacyTargetId,...(provider==='custom'?{endpoint}:{}),legacyReady:runtimeSupported&&uniqueKey&&legacyTargetId==='allowed'&&['configured','not_required'].includes(credential)&&modelStatus==='configured'&&['configured','not_required'].includes(endpoint)};
  }),disclaimer:'Local configuration shape only. No credentials or model IDs displayed, no network, no authentication or model availability validation. Explicit targets can use separately approved model IDs.'};
}
if(isMainModule(import.meta.url)){const r=doctor();console.log(JSON.stringify(r,null,2));if(!r.runtimeSupported)process.exitCode=1;}
