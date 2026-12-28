import {explicitlyTrue,snapshotFields,snapshotEnv} from './request-data.mjs';
import {readInputBytes} from './input-body.mjs';
import {parseStrictJson} from './strict-json.mjs';
// Single-target smoke test; default CLI mode is offline. No automatic retries.
import {pathToFileURL} from 'node:url';
import {planDetails,race} from './race.mjs';
import {EXECUTABLE_PROVIDER_IDS,isLocalProvider} from './providers.mjs';
import {isMainModule} from './main-module.mjs';
const fail=code=>Object.assign(new Error(code),{code});
const exact=(x,keys)=>x!==null&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).every(k=>keys.includes(k));
const providers=new Set(EXECUTABLE_PROVIDER_IDS);
const prompt='What is 19 + 23? Return only the integer, with no explanation.';
function prepare(input,env){
  env=snapshotEnv(env);
  input=snapshotFields(input,{provider:'invalid_acceptance_input',model:'invalid_acceptance_input',allowCloud:'acceptance_cloud_approval_and_budget_required',rate:'invalid_rates',estimatedBudgetUsd:'invalid_budget',timeoutMs:'invalid_limits',maxTokens:'invalid_limits'},'invalid_acceptance_input');
  if(!exact(input,['provider','model','allowCloud','rate','estimatedBudgetUsd','timeoutMs','maxTokens'])||!providers.has(input.provider)||typeof input.model!=='string')throw fail('invalid_acceptance_input');
  const cloud=!isLocalProvider(input.provider);
  if(cloud&&(!explicitlyTrue(input,'allowCloud')||!exact(input.rate,['inputUsdPerMillion','outputUsdPerMillion'])||typeof input.estimatedBudgetUsd!=='number'))throw fail('acceptance_cloud_approval_and_budget_required');
  if(!cloud&&(input.allowCloud!==undefined&&input.allowCloud!==false||input.rate!==undefined||input.estimatedBudgetUsd!==undefined))throw fail('invalid_acceptance_input');
  const request={prompt,targets:[{id:'smoke',provider:input.provider,model:input.model}],allowCloud:cloud,maxTokens:(input.maxTokens===undefined?64:input.maxTokens),timeoutMs:(input.timeoutMs===undefined?30000:input.timeoutMs),maxCloudCalls:cloud?1:0,maxTotalCalls:1,maxConcurrency:1,check:{kind:'number',expected:42,absoluteTolerance:0},...(cloud?{rates:{smoke:input.rate},estimatedBudgetUsd:input.estimatedBudgetUsd}:{})};
  return {request,...planDetails(request,env)};
}
export function acceptancePlanDetails(input,env=process.env){const {planned,amounts}=prepare(input,env);return {amounts,planned:{...planned,scope:'single_target_smoke',execution:'not_run',prompt,expected:'42'}};}
export function acceptancePlan(input,env=process.env){return acceptancePlanDetails(input,env).planned;}
export async function acceptance(input,{env=process.env,fetcher=fetch,execute=false}={}){
  if(execute!==true)return acceptancePlan(input,env);
  env=snapshotEnv(env);
  const {request}=prepare(input,env);
  const out=await race(request,{env,fetcher});const r=out.results[0];
  const passed=out.provisionalTargetId==='smoke';
  return {scope:'single_target_smoke',status:passed?'pass':'fail',execution:'attempted',provider:r.provider,model:r.model,latencyMs:r.latencyMs??null,completion:r.finish??null,verification:passed?'passed':'not_passed',error:r.error??null,errorCategory:r.errorCategory??null,usage:r.usage??null,budget:out.budget,environment:{platform:process.platform,node:process.versions.node},recordedAt:new Date().toISOString(),disclaimer:'One fixed numeric smoke test only; not a model quality benchmark, independent audit, billing guarantee or agent-host acceptance. Transport may be a test fixture. Raw answers and credentials are not included.'};
}
export function acceptanceExitCode(out){return out.status==='pass'||out.status==='planned'?0:2;}
async function main(){try{
  const flags=process.argv.slice(2);if(flags.length>1||flags.length===1&&!['--plan','--execute'].includes(flags[0]))throw fail('invalid_cli_option');
  const inputBytes=await readInputBytes(process.stdin,16384,()=>fail('input_too_large'));
  let input;try{input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(inputBytes),{exactNumbers:true});}catch{throw fail('invalid_json_input');}
  const out=await acceptance(input,{execute:flags[0]==='--execute'});console.log(JSON.stringify(out,null,2));process.exitCode=acceptanceExitCode(out);
}catch(e){console.log(JSON.stringify({status:'error',error:e?.code&&/^[a-z_]+$/.test(e.code)?e.code:'unexpected_error'}));process.exitCode=1;}}
if(isMainModule(import.meta.url))await main();
