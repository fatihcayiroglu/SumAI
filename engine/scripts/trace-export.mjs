// Opt-in, redacted execution trace export (RC87).
//
// A trace is built by copying an explicit allowlist of operational fields out of a race
// report; nothing else is copied, so fields added to reports later are excluded by default.
// Prompts are never included. Response text is replaced by a SHA-256 digest and a character
// count unless the caller opts in to text separately, and even then any value containing a
// configured provider credential is withheld. Model identifiers can be hashed as well.
//
// Writing a trace is a separate, explicit step to a path the caller chooses; it never
// overwrites an existing file (exclusive publication, fail closed where unavailable).
import {createHash} from 'node:crypto';
import {containsCredential} from './credentials.mjs';
import {PROVIDER_KEY_ENVS} from './providers.mjs';
import {snapshotRequest,snapshotEnv,explicitlyTrue} from './request-data.mjs';
import {publishAtomicFile} from './atomic-storage.mjs';
import {validateSnapshotPath} from './history.mjs';
import {readInputBytes} from './input-body.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {isMainModule} from './main-module.mjs';
const fail=code=>Object.assign(new Error(code),{code});
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const sha=s=>createHash('sha256').update(s,'utf8').digest('hex');
const num=x=>Number.isSafeInteger(x)&&x>=0?x:null;
const usd=x=>typeof x==='number'&&Number.isFinite(x)&&x>=0?x:null;
const word=x=>typeof x==='string'&&/^[A-Za-z0-9_.:-]{1,64}$/.test(x)?x:null;
const chars=s=>{let n=0;for(const _ of s)n++;return n;};
function usage(u){
  if(!object(u))return null;
  const out={};
  for(const k of ['inputTokens','outputTokens','candidateTokens','thoughtTokens','cacheCreationTokens','cacheReadTokens','reasoningTokens'])if(Object.hasOwn(u,k))out[k]=num(u[k]);
  if(typeof u.accountingComplete==='boolean')out.accountingComplete=u.accountingComplete;
  if(Object.hasOwn(u,'categories'))out.categories=!object(u.categories)?null:Object.fromEntries(['uncachedInput','cachedInput','cacheWrite','output'].map(k=>[k,num(u.categories[k])]));
  return out;
}
export function buildTrace(report,{optIn,includeText=false,hashModels=false,env=process.env}={}){
  if(optIn!==true)throw fail('trace_export_opt_in_required');
  if(typeof includeText!=='boolean'||typeof hashModels!=='boolean')throw fail('invalid_trace_options');
  let r;try{r=snapshotRequest(report,'invalid_trace_report');}catch{throw fail('invalid_trace_report');}
  if(!object(r)||!Array.isArray(r.results)||r.results.length>64)throw fail('invalid_trace_report');
  const environment=snapshotEnv(env),secrets=PROVIDER_KEY_ENVS.map(k=>environment[k]).filter(k=>typeof k==='string'&&k.length);
  const clean=s=>typeof s==='string'&&!containsCredential(s,secrets)?s:null;
  const model=m=>{const v=clean(m);return v===null?null:hashModels?'sha256:'+sha(v).slice(0,16):v;};
  let withheld=0;
  const results=r.results.map(x=>{
    if(!object(x))throw fail('invalid_trace_report');
    const text=typeof x.text==='string'?x.text:null;
    let textField=null;
    if(text!==null){
      textField={sha256:sha(text),characters:chars(text)};
      if(includeText){if(containsCredential(text,secrets)){withheld++;textField.text=null;textField.withheld='credential_detected';}else textField.text=text;}
    }
    return {targetId:word(x.targetId),provider:word(x.provider),model:model(x.model),status:word(x.status),error:word(x.error),errorCategory:word(x.errorCategory),reason:word(x.reason),latencyMs:num(x.latencyMs),attempts:num(x.attempts),retryAfterStatus:['absent','valid','unusable'].includes(x.retryAfterStatus)?x.retryAfterStatus:null,retryAfterSeconds:x.retryAfterStatus==='valid'&&num(x.retryAfterSeconds)!==null&&x.retryAfterSeconds<=604800?x.retryAfterSeconds:null,finish:word(x.finish),usage:usage(x.usage),
      verification:object(x.verification)?{kind:word(x.verification.kind),passed:typeof x.verification.passed==='boolean'?x.verification.passed:null,reason:word(x.verification.reason)}:null,response:textField};
  });
  const b=object(r.budget)?r.budget:{};
  const privacy=object(r.privacy)&&Array.isArray(r.privacy.decisions)?{mode:word(r.privacy.mode),decisions:r.privacy.decisions.filter(object).map(d=>({targetId:word(d.targetId),provider:word(d.provider),basis:word(d.basis),source:object(d.dataHandling)?word(d.dataHandling.source):null,checkedAt:object(d.dataHandling)?word(d.dataHandling.checkedAt):null}))}:null;
  return {schemaVersion:1,kind:'sumai_execution_trace',status:word(r.status),selectionStatus:word(r.selectionStatus),provisionalTargetId:word(r.provisionalTargetId),mode:word(r.mode),
    routing:object(r.routing)?{policy:word(r.routing.policy),task:word(r.routing.task),orderedTargetIds:Array.isArray(r.routing.orderedTargetIds)?r.routing.orderedTargetIds.map(word):[]}:null,
    session:object(r.session)?{kept:typeof r.session.kept==='boolean'?r.session.kept:null,reason:word(r.session.reason)}:null,
    privacy,budget:{plannedCloudCalls:num(b.plannedCloudCalls),attemptedCloudCalls:num(b.attemptedCloudCalls),plannedEstimatedUsd:usd(b.plannedEstimatedUsd),observedEstimatedUsd:usd(b.observedEstimatedUsd),catalogVersion:object(b.pricing)?word(b.pricing.catalogVersion):null},
    results,redaction:{prompt:'omitted',responseText:includeText?'included_unless_credential_detected':'digest_only',models:hashModels?'hashed':'plain',fields:'allowlist_only',textWithheld:withheld},
    disclaimer:'Opt-in operational trace. Prompts are never exported. Cost figures are estimates, not invoices. Credential screening covers configured provider keys only; it is not a general secret scanner.'};
}
export async function writeTrace(path,trace,{fs}={}){
  validateSnapshotPath(path);
  if(!object(trace)||trace.kind!=='sumai_execution_trace'||trace.schemaVersion!==1)throw fail('invalid_trace');
  return publishAtomicFile(path,JSON.stringify(trace,null,2)+'\n',{purpose:'atomic',requireExclusive:true,...(fs?{fs}:{})});
}
// CLI: stdin {"optIn":true,"report":{...},"includeText"?:bool,"hashModels"?:bool}. Prints the trace;
// "--save-new <path>" additionally publishes it to a new file and never overwrites an existing one.
export function traceFromCliInput(input,env=process.env){
  if(!object(input)||Object.keys(input).some(k=>!['optIn','report','includeText','hashModels'].includes(k)))throw fail('invalid_trace_options');
  return buildTrace(input.report,{optIn:input.optIn,includeText:input.includeText??false,hashModels:input.hashModels??false,env});
}
if(isMainModule(import.meta.url)){
  try{
    const args=process.argv.slice(2);if(args.length!==0&&(args.length!==2||args[0]!=='--save-new'))throw fail('invalid_cli_option');
    const bytes=await readInputBytes(process.stdin,4_000_000,()=>fail('input_too_large'));
    let input;try{input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(bytes));}catch{throw fail('invalid_json_input');}
    const trace=traceFromCliInput(input);
    if(args.length===2)await writeTrace(args[1],trace);
    console.log(JSON.stringify(trace,null,2));
  }catch(e){console.log(JSON.stringify({status:'error',error:e?.code&&/^[a-z_]+$/.test(e.code)?e.code:'trace_export_failed'}));process.exitCode=1;}
}
