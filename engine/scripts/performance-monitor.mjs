// Offline, task-scoped operational evidence. No prompts, answer text, network,
// persistent telemetry, hidden retries or claims of factual model accuracy.
import {snapshotRequest,snapshotEnv} from './request-data.mjs';
import {metricFields,metricArray} from './metrics-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
import {EXECUTABLE_PROVIDER_IDS,PROVIDER_KEY_ENVS} from './providers.mjs';
import {isComplete} from './completion.mjs';
import {wilsonInterval95} from './accuracy-profile.mjs';
import {containsCredential} from './credentials.mjs';
import {readInputBytes} from './input-body.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {isMainModule} from './main-module.mjs';

const fail=(code='invalid_performance_evidence')=>Object.assign(new Error(code),{code});
const dayMs=86400000;
const int=(x,min,max)=>Number.isSafeInteger(x)&&x>=min&&x<=max;
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const exact=(x,keys)=>object(x)&&Object.keys(x).length===keys.length&&keys.every(k=>Object.hasOwn(x,k));
const list=(x,min,max)=>Array.isArray(x)&&x.length>=min&&x.length<=max&&hasDenseEntries(x);
const tasks=new Set(['general','code','math','writing','analysis']);
const providers=new Set(EXECUTABLE_PROVIDER_IDS.filter(p=>p!=='custom'));
const id=x=>typeof x==='string'&&/^[a-z][a-z0-9_-]{0,63}$/.test(x);
const model=x=>typeof x==='string'&&/^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$/.test(x)&&!x.includes('..');
const key=(provider,model)=>JSON.stringify([provider,model]);
const outcomes=new Set(['complete','incomplete','error','skipped','uncertain']);
const finishes=new Set([null,'stop','STOP','end_turn','stop_sequence','length','MAX_TOKENS','max_tokens','refusal','blocked','tool_calls','incomplete']);
const keysFrom=env=>PROVIDER_KEY_ENVS.map(k=>env[k]).filter(k=>typeof k==='string'&&k.length);
const safeIdentity=(p,m,keys)=>providers.has(p)&&model(m)&&!containsCredential(p,keys)&&!containsCredential(m,keys);

function utcDay(x){
  if(typeof x!=='string'||!/^\d{4}-\d{2}-\d{2}$/.test(x))throw fail();
  const value=Date.parse(x+'T00:00:00Z');
  if(!int(value,0,253402300799999)||new Date(value).toISOString().slice(0,10)!==x)throw fail();
  return value;
}
const todayOf=now=>{
  if(!int(now,0,253402300799999))throw fail('invalid_time');
  return Math.floor(now/dayMs)*dayMs;
};
const dateOf=day=>new Date(day).toISOString().slice(0,10);

function validateTargets(targets,keys){
  if(!list(targets,1,6))throw fail();
  const identities=new Set(),ids=new Set();
  for(const t of targets){
    if(!exact(t,['id','provider','model'])||!id(t.id)||containsCredential(t.id,keys)||!safeIdentity(t.provider,t.model,keys))throw fail();
    const k=key(t.provider,t.model);
    if(ids.has(t.id)||identities.has(k))throw fail();
    ids.add(t.id);identities.add(k);
  }
  return identities;
}

// Project only the metrics of a race report. Explicit caller-supplied run ID
// and date are retained, but neither is authenticated. Skipped calls are not
// samples, while a skipped row with a nonzero attempted count is uncertain.
export function recordPerformance(raw,env=process.env,{now=Date.now}={}){
  const keys=keysFrom(snapshotEnv(env)),today=todayOf(now());
  const input=metricFields(raw,['runId','observedOn','report'],fail,{exact:true});
  if(!exact(input,['runId','observedOn','report'])||!id(input.runId)||containsCredential(input.runId,keys))throw fail();
  if(utcDay(input.observedOn)>today)throw fail('future_performance_evidence');
  const {results}=metricFields(input.report,['results'],fail);
  const seen=new Set();
  const clean=metricArray(results,1,6,fail).map(value=>{
    const row=metricFields(value,['provider','model','status','attempts'],fail);
    if(!safeIdentity(row.provider,row.model,keys)||!['ok','error','not_called'].includes(row.status))throw fail();
    const k=key(row.provider,row.model);
    if(seen.has(k))throw fail();seen.add(k);
    const attempts=row.attempts===undefined?(row.status==='not_called'?0:1):row.attempts;
    if(!int(attempts,row.status==='not_called'?0:1,3))throw fail();
    let outcome,latencyMs=null;
    if(row.status==='not_called')outcome=attempts>0?'uncertain':'skipped';
    else{
      ({latencyMs}=metricFields(value,['latencyMs'],fail));
      if(!int(latencyMs,0,3600000))throw fail();
      if(row.status==='error')outcome='error';
      else{
        const {finish}=metricFields(value,['finish'],fail);
        if(!finishes.has(finish))throw fail();
        outcome=isComplete({...row,finish})?'complete':'incomplete';
      }
    }
    return {provider:row.provider,model:row.model,outcome,latencyMs};
  });
  return {status:'performance_observation_recorded',observation:{runId:input.runId,observedOn:input.observedOn,results:clean},
    disclaimer:'Metadata projection only; no persistence or authentication. One sample per attempted target/run, including retried runs, not one per HTTP call. Keep run IDs and model names non-sensitive.'};
}

function validatePolicy(p,now){
  if(!exact(p,['asOf','recentDays','baselineDays','minSamples','preferredCompletionPercent','completionDropPoints','latencyIncreasePercent','minLatencyIncreaseMs'])||
    !int(p.recentDays,1,30)||!int(p.baselineDays,1,90)||!int(p.minSamples,5,200)||
    !int(p.preferredCompletionPercent,1,100)||!int(p.completionDropPoints,1,100)||
    !int(p.latencyIncreasePercent,1,1000)||!int(p.minLatencyIncreaseMs,1,3600000))throw fail();
  const today=todayOf(now);
  if(utcDay(p.asOf)!==today)throw fail('performance_day_changed');
  const recentStart=today-(p.recentDays-1)*dayMs,baselineStart=recentStart-p.baselineDays*dayMs;
  if(baselineStart<0)throw fail();
  return {today,recentStart,baselineStart};
}
const bucket=()=>({attempted:0,complete:0,incomplete:0,errors:0,uncertain:0,skipped:0,latencies:[]});
function summarizeBucket(b,minSamples,windowRuns){
  const {latencies,...counts}=b;
  latencies.sort((a,b)=>a-b);
  const sufficient=b.attempted>=minSamples;
  return {...counts,missing:windowRuns-b.attempted-b.skipped,attemptCoverage:windowRuns?b.attempted/windowRuns:null,sufficient,completionRate:b.attempted?b.complete/b.attempted:null,
    completionInterval95:sufficient?wilsonInterval95(b.complete,b.attempted):null,
    // An uncertain attempt has no known terminal latency; never present a
    // partial distribution as a fully observed p95 for that window.
    p95LatencyMs:sufficient&&latencies.length===b.attempted?latencies[Math.ceil(latencies.length*.95)-1]:null};
}
function add(b,r){
  if(r.outcome==='skipped'){b.skipped++;return;}
  b.attempted++;
  if(r.outcome==='complete')b.complete++;
  else if(r.outcome==='incomplete')b.incomplete++;
  else if(r.outcome==='error')b.errors++;
  else b.uncertain++;
  if(r.latencyMs!==null)b.latencies.push(r.latencyMs);
}

export function performanceWindow(raw,env=process.env,{now=Date.now,knownKeys}={}){
  const input=snapshotRequest(raw,'invalid_performance_evidence'),keys=knownKeys??keysFrom(snapshotEnv(env));
  if(!exact(input,['targets','task','evidence','policy'])||!tasks.has(input.task))throw fail();
  const identities=validateTargets(input.targets,keys),{evidence,policy}=input;
  const {today,recentStart,baselineStart}=validatePolicy(policy,now());
  if(!exact(evidence,['schemaVersion','task','runs'])||evidence.schemaVersion!==1||evidence.task!==input.task||!list(evidence.runs,0,1000))throw fail();
  const seenRuns=new Set(),buckets=new Map(input.targets.map(t=>[key(t.provider,t.model),{recent:bucket(),baseline:bucket()}]));
  let recentRuns=0,baselineRuns=0,expiredRuns=0;
  for(const run of evidence.runs){
    if(!exact(run,['runId','observedOn','results'])||!id(run.runId)||containsCredential(run.runId,keys)||seenRuns.has(run.runId)||!list(run.results,1,6))throw fail();
    seenRuns.add(run.runId);
    const day=utcDay(run.observedOn);
    if(day>today)throw fail('future_performance_evidence');
    const window=day>=recentStart?'recent':day>=baselineStart?'baseline':null;
    if(window==='recent')recentRuns++;else if(window==='baseline')baselineRuns++;else expiredRuns++;
    const seen=new Set();
    for(const row of run.results){
      if(!exact(row,['provider','model','outcome','latencyMs'])||!safeIdentity(row.provider,row.model,keys)||!outcomes.has(row.outcome))throw fail();
      const k=key(row.provider,row.model);
      if(!identities.has(k)||seen.has(k))throw fail();seen.add(k);
      if(['skipped','uncertain'].includes(row.outcome)?row.latencyMs!==null:!int(row.latencyMs,0,3600000))throw fail();
      if(window)add(buckets.get(k)[window],row);
    }
  }
  const rows=input.targets.map(t=>{
    const data=buckets.get(key(t.provider,t.model)),r=summarizeBucket(data.recent,policy.minSamples,recentRuns),b=summarizeBucket(data.baseline,policy.minSamples,baselineRuns);
    const comparison=r.sufficient&&b.sufficient;
    const change= comparison?(r.completionRate-b.completionRate)*100:null;
    const latencyComparable=r.p95LatencyMs!==null&&b.p95LatencyMs!==null;
    const latencyDelta=latencyComparable?r.p95LatencyMs-b.p95LatencyMs:null;
    // Non-overlapping descriptive Wilson intervals plus caller-declared
    // minimum point drop. Integer cross-products avoid a rounding boundary.
    const completionDrop=comparison&&b.completionInterval95.lower>r.completionInterval95.upper&&
      (b.complete*r.attempted-r.complete*b.attempted)*100>=policy.completionDropPoints*b.attempted*r.attempted;
    const latencyIncrease=latencyComparable&&latencyDelta>=policy.minLatencyIncreaseMs&&
      latencyDelta*100>=policy.latencyIncreasePercent*b.p95LatencyMs;
    const preference=r.sufficient&&r.completionInterval95.lower>=policy.preferredCompletionPercent/100;
    const tier=!r.sufficient?3:!preference?2:completionDrop||latencyIncrease?1:0;
    const status=['meets_preference','degraded_but_meets_preference','below_preference','insufficient_recent'][tier];
    return {targetId:t.id,status,recent:r,baseline:b,comparisonAvailable:comparison,
      completionChangePoints:change,completionDropDetected:completionDrop,latencyComparisonAvailable:latencyComparable,
      latencyChangeMs:latencyDelta,latencyIncreaseDetected:latencyIncrease,tier};
  });
  const ordered=rows.slice().sort((a,b)=>a.tier-b.tier||
    (b.recent.completionInterval95?.lower??0)-(a.recent.completionInterval95?.lower??0)||
    ((a.recent.p95LatencyMs??Infinity)===(b.recent.p95LatencyMs??Infinity)?0:(a.recent.p95LatencyMs??Infinity)<(b.recent.p95LatencyMs??Infinity)?-1:1));
  const byId=new Map(input.targets.map(t=>[t.id,t]));
  // This optional export uses the existing RC98 history schema. It excludes
  // sparse and uncertain-latency samples rather than inventing a percentile.
  const recentHistory=ordered.filter(r=>r.recent.sufficient&&r.recent.p95LatencyMs!==null).map(r=>{
    const t=byId.get(r.targetId);return {provider:t.provider,model:t.model,attempted:r.recent.attempted,complete:r.recent.complete,p95LatencyMs:r.recent.p95LatencyMs};
  });
  return {status:'performance_analyzed',task:input.task,asOf:policy.asOf,
    windows:{recent:{from:dateOf(recentStart),through:dateOf(today),runs:recentRuns},
      baseline:{from:dateOf(baselineStart),through:dateOf(recentStart-dayMs),runs:baselineRuns},expiredRuns},
    policy,targets:ordered.map(({tier,...r})=>r),orderedTargetIds:ordered.map(r=>r.targetId),recentHistory,
    disclaimer:'Unauthenticated caller task labels, dates, IDs and outcomes; duplicate run IDs only, not duplicate measurements. Completion is not factual accuracy. Wilson intervals and p95 alarms are descriptive, not causal or statistically calibrated predictions. Missing models and skipped calls are not samples; coverage is reported because selection may bias observations; uncertain attempted rows count against completion. Ordering preference only, not a dispatch or qualification gate.'};
}

if(isMainModule(import.meta.url)){
  try{
    const option=process.argv[2];
    if(process.argv.length!==3||!['--record','--analyze'].includes(option))throw fail('invalid_cli_option');
    const bytes=await readInputBytes(process.stdin,2000000,()=>fail('input_too_large'));
    let input;try{input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(bytes),{exactNumbers:true});}catch{throw fail('invalid_json_input');}
    console.log(JSON.stringify(option==='--record'?recordPerformance(input):performanceWindow(input),null,2));
  }catch(e){
    const safe=['invalid_performance_evidence','invalid_time','performance_day_changed','future_performance_evidence','invalid_cli_option','input_too_large','invalid_json_input'];
    console.log(JSON.stringify({status:'error',error:safe.includes(e?.code)?e.code:'invalid_performance_evidence'}));process.exitCode=1;
  }
}
