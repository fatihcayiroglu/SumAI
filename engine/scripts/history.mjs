import {metricArray,metricFields,metricRun} from './metrics-data.mjs';
import {snapshotRequest,snapshotEnv} from './request-data.mjs';
import {readInputBytes} from './input-body.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {publishAtomicFile,cleanupOrphans} from './atomic-storage.mjs';
// Explicit, bounded offline metrics snapshots. No automatic logging or network.
import {createHash} from 'node:crypto';
import {posix,win32} from 'node:path';
import {pathToFileURL} from 'node:url';
import {summarize} from './benchmark.mjs';
import {EXECUTABLE_PROVIDER_IDS,PROVIDER_KEY_ENVS} from './providers.mjs';
import {isMainModule} from './main-module.mjs';
const fail=()=>Object.assign(new Error('invalid_history'),{code:'invalid_history'});
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const exact=(x,keys)=>object(x)&&Object.keys(x).every(k=>keys.includes(k));
const same=(a,b)=>{if(typeof a!=='object'||a===null||typeof b!=='object'||b===null)return Object.is(a,b);if(Array.isArray(a)!==Array.isArray(b))return false;const ka=Object.keys(a),kb=Object.keys(b);return ka.length===kb.length&&ka.every(k=>Object.hasOwn(b,k)&&same(a[k],b[k]));};
const finishes=new Set(['stop','STOP','end_turn','stop_sequence','length','MAX_TOKENS','max_tokens']);
const kinds=new Set(['number','json','javascript-script-syntax','exact-text']);
const idPattern=/^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$/;
const evidenceProviders=EXECUTABLE_PROVIDER_IDS.filter(p=>p!=='custom');
const providers=new Set(evidenceProviders);
const knownKeys=env=>PROVIDER_KEY_ENVS.map(k=>env[k]).filter(k=>typeof k==='string'&&k.length);
function project(report,env){
  report=metricRun(report,fail);
  const keys=knownKeys(env);
  const results=report.results.map(r=>{
    if(!object(r)||!providers.has(r.provider)||typeof r.model!=='string'||!idPattern.test(r.model)||r.model.includes('..')||keys.some(k=>r.model.includes(k)||r.provider.includes(k))||!['ok','error','not_called'].includes(r.status))throw fail();
    const o={provider:r.provider,model:r.model,status:r.status};
    if(r.status!=='not_called')o.latencyMs=r.latencyMs;
    if(r.status==='ok'){
      o.finish=finishes.has(r.finish)?r.finish:null;
      if(r.verification&&kinds.has(r.verification.kind))o.verification={kind:r.verification.kind,passed:r.verification.passed};
    }
    return o;
  });
  const run={results};summarize([run],env);return run;
}
function snapshot(previous,env){
  if(previous===undefined)return {schemaVersion:1,runs:[]};
  previous=snapshotRequest(previous,'invalid_history');
  if(!exact(previous,['schemaVersion','runs'])||previous.schemaVersion!==1||!Array.isArray(previous.runs)||previous.runs.length>1000)throw fail();
  const runs=[];
  for(let i=0;i<previous.runs.length;i++){
    if(!Object.hasOwn(previous.runs,i))throw fail();
    const run=previous.runs[i];
    if(!exact(run,['results']))throw fail();
    const clean=project(run,env);
    if(!same(run,clean))throw fail(); // canonical snapshots only; no extra text fields
    runs.push(clean);
  }
  return {schemaVersion:1,runs};
}
export function updateHistory(input,env=process.env){
  env=snapshotEnv(env);
  input=metricFields(input,['previous','report','targets'],fail,{exact:true});
  input.targets=metricArray(input.targets,1,6,fail).map(t=>metricFields(t,['provider','model'],fail,{exact:true}));
  const wanted=new Set(),keys=knownKeys(env);
  for(const t of input.targets){if(!exact(t,['provider','model'])||!providers.has(t.provider)||typeof t.model!=='string'||!idPattern.test(t.model)||t.model.includes('..')||keys.some(k=>t.model.includes(k)||t.provider.includes(k)))throw fail();const key=JSON.stringify([t.provider,t.model]);if(wanted.has(key))throw fail();wanted.add(key);}
  const state=snapshot(input.previous,env);
  if(Object.hasOwn(input,'report')){state.runs.push(project(input.report,env));if(state.runs.length>1000)state.runs.shift();}
  const summary=state.runs.length?summarize(state.runs,env):{models:[]};
  const history=summary.models.filter(m=>wanted.has(JSON.stringify([m.provider,m.model]))&&m.attempted>0).map(({provider,model,attempted,complete,p95LatencyMs})=>({provider,model,attempted,complete,p95LatencyMs}));
  return {status:'history_ready',snapshot:state,history,sha256:createHash('sha256').update(JSON.stringify(state)).digest('hex'),disclaimer:'User-supplied, unauthenticated observations; duplicate submissions are not detected. Keep model IDs non-sensitive. No prompts or answer text retained. Digest is not authentication.'};
}
// Keep the explicitly approved destination a normal portable file, not a device or stream.
const normalName=name=>name.length>0&&!/[\x00-\x1f<>:"/\\|?*]/u.test(name)&&!/[. ]$/.test(name)&&!/^(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³]|conin\$|conout\$)$/i.test(name.split('.')[0].trimEnd());
export function validateSnapshotPath(path,platform=process.platform){
  if(typeof path!=='string'||!path.endsWith('.json')||path.length>4096||/[\x00-\x1f]/u.test(path))throw fail();
  const windows=platform==='win32', parser=windows?win32:posix;
  if(!normalName(parser.basename(path)))throw fail();
  if(windows){
    // No UNC/device namespaces or drive-relative aliases. Ordinary absolute drive paths remain supported.
    if(/^[\\/]{2}/.test(path)||/^[a-z]:(?![\\/])/i.test(path))throw fail();
    const rest=path.slice(parser.parse(path).root.length);
    for(const part of rest.split(/[\\/]/).filter(Boolean))if(part!=='.'&&part!=='..'&&!normalName(part))throw fail();
  }
}
export async function saveNew(path,state,env=process.env,{fs}={}){
  env=snapshotEnv(env);
  // Never overwrite or follow an existing destination symlink. Parent directory must be user-controlled.
  validateSnapshotPath(path);
  if(state===undefined)throw fail();
  const clean=snapshot(state,env);
  // Hard-link publication is atomic and refuses an existing destination. saveNew must never
  // overwrite, so where hard links are unsupported it fails closed (RC87) rather than race.
  // Post-publication cleanup failures are reported on the result, never as publish failure.
  return publishAtomicFile(path,JSON.stringify(clean,null,2)+'\n',{purpose:'history',requireExclusive:true,...(fs?{fs}:{})});
}
export function cleanupHistoryOrphans(directory,options={}){
  return cleanupOrphans(directory,{...options,purpose:'history'});
}
if(isMainModule(import.meta.url)){
  try{const args=process.argv.slice(2);if(args.length!==0&&(args.length!==2||args[0]!=='--save-new'))throw fail();const inputBytes=await readInputBytes(process.stdin,16_000_000,()=>fail());const out=updateHistory(parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(inputBytes),{exactNumbers:true}));if(args.length)await saveNew(args[1],out.snapshot);console.log(JSON.stringify(out,null,2));}catch{console.log(JSON.stringify({status:'error',error:'history_operation_failed'}));process.exitCode=1;}
}
