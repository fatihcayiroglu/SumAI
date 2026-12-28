import {readInputBytes} from './input-body.mjs';
import {parseStrictJson} from './strict-json.mjs';
// Explicit offline labeled evidence. No network, persistence, or authentication.
import {pathToFileURL} from 'node:url';
import {evaluate} from './evaluate.mjs';
import {EXECUTABLE_PROVIDER_IDS} from './providers.mjs';
import {hasDenseEntries} from './dense-array.mjs';
import {snapshotRequest,snapshotEnv} from './request-data.mjs';
import {isMainModule} from './main-module.mjs';
const fail=()=>Object.assign(new Error('invalid_accuracy_profile'),{code:'invalid_accuracy_profile'});
const exact=(x,keys)=>x!==null&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).length===keys.length&&keys.every(k=>Object.hasOwn(x,k));
const int=(x,min,max)=>Number.isSafeInteger(x)&&x>=min&&x<=max;
const tasks=['general','code','math','writing','analysis'];
export const DIFFICULTIES=Object.freeze(['simple','standard','complex']);
const providers=EXECUTABLE_PROVIDER_IDS.filter(p=>p!=='custom');
const outcomes=['correct','incorrect','incomplete','error','notCalled','missing'];
const model=x=>typeof x==='string'&&/^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$/.test(x)&&!x.includes('..');
const key=(provider,model)=>JSON.stringify([provider,model]);
const normalizePrompt=prompt=>prompt.trim().normalize('NFC').replace(/\s+/gu,' ');
const DAY_MS=86400000;
const MAX_TIMELINE_BATCHES=24;
// UTC calendar days, not caller-local dates, and no permissive Date.parse rollover.
function utcDay(value){
  if(typeof value!=='string'||!/^\d{4}-\d{2}-\d{2}$/.test(value))throw fail();
  const t=Date.parse(value+'T00:00:00Z');
  if(!Number.isSafeInteger(t)||t<0||new Date(t).toISOString().slice(0,10)!==value)throw fail();
  return t;
}
function timelineEntries(batches,entryKeys){
  if(!Array.isArray(batches)||!hasDenseEntries(batches)||batches.length<1||batches.length>MAX_TIMELINE_BATCHES)throw fail();
  const seen=new Set();
  return batches.map(b=>{
    if(!exact(b,entryKeys)||!DIFFICULTIES.includes(b.difficulty))throw fail();
    const day=utcDay(b.evaluatedOn),id=JSON.stringify([b.difficulty,day]);
    if(seen.has(id))throw fail();seen.add(id);
    return {batch:b,day};
  });
}
// Descriptive 95% Wilson interval, not a calibrated prediction of future quality.
// The caller must not assume that supplied cases are representative or independent.
export function wilsonInterval95(correct,n){
  const z=1.959963984540054,p=correct/n,z2=z*z,den=1+z2/n;
  const center=(p+z2/(2*n))/den,radius=z*Math.sqrt((p*(1-p)+z2/(4*n))/n)/den;
  return {lower:correct===0?0:Math.max(0,center-radius),upper:correct===n?1:Math.min(1,center+radius)};
}
export function buildProfile(input,env=process.env){
  let source;
  try{source=snapshotRequest(input,'invalid_accuracy_profile');}catch{throw fail();}
  if(!exact(source,['task','evaluation'])||!tasks.includes(source.task))throw fail();
  const e=evaluate(source.evaluation,env);
  const prompts=source.evaluation.cases.map(c=>normalizePrompt(c.prompt));
  if(new Set(prompts).size!==prompts.length)throw fail(); // repeated exact prompts are not independent samples
  if(e.models.some(m=>!providers.includes(m.provider)))throw fail(); // custom identity is endpoint dependent
  return {schemaVersion:1,task:source.task,caseCount:e.caseCount,models:e.models.map(m=>({provider:m.provider,model:m.model,...Object.fromEntries(outcomes.map(k=>[k,m[k]]))}))};
}
// Build difficulty-stratified evidence offline, without echoing any sample text.
// Reject cross-stratum duplicate normalized prompts as well as within-bucket repeats.
export function buildDifficultyProfiles(input,env=process.env){
  let source;
  try{source=snapshotRequest(input,'invalid_accuracy_profile');}catch{throw fail();}
  if(!exact(source,['task','evaluations'])||!tasks.includes(source.task)||!source.evaluations||typeof source.evaluations!=='object'||Array.isArray(source.evaluations))throw fail();
  const entries=Object.entries(source.evaluations),environment=snapshotEnv(env),seen=new Set();
  if(entries.length<1||entries.some(([tier])=>!DIFFICULTIES.includes(tier)))throw fail();
  const difficultyProfiles=Object.fromEntries(entries.map(([tier,evaluation])=>{
    const profile=buildProfile({task:source.task,evaluation},environment);
    for(const c of evaluation.cases){const p=normalizePrompt(c.prompt);if(seen.has(p))throw fail();seen.add(p);}
    return [tier,profile];
  }));
  return {task:source.task,difficultyProfiles,scope:'caller_supplied_difficulty_labels',
    disclaimer:'Difficulty labels and references are unauthenticated; duplicate normalized prompts are rejected, but semantic duplication and representativeness are not established.'};
}
// Rebuild from raw independently labeled batches when new evidence is available.
// The resulting aggregate timeline contains neither prompt/reference text nor digests.
// Duplicate normalized prompts are refused across the whole supplied archive.
export function buildEvidenceTimeline(input,env=process.env){
  let source;
  try{source=snapshotRequest(input,'invalid_accuracy_profile');}catch{throw fail();}
  if(!exact(source,['task','batches'])||!tasks.includes(source.task))throw fail();
  const entries=timelineEntries(source.batches,['difficulty','evaluatedOn','evaluation']);
  const environment=snapshotEnv(env),seen=new Set();
  const batches=entries.map(({batch,day})=>{
    const profile=buildProfile({task:source.task,evaluation:batch.evaluation},environment);
    for(const c of batch.evaluation.cases){const p=normalizePrompt(c.prompt);if(seen.has(p))throw fail();seen.add(p);}
    return {difficulty:batch.difficulty,evaluatedOn:batch.evaluatedOn,profile,day};
  }).sort((a,b)=>b.day-a.day||DIFFICULTIES.indexOf(a.difficulty)-DIFFICULTIES.indexOf(b.difficulty));
  return {schemaVersion:1,task:source.task,batches:batches.map(({day,...b})=>b)};
}
export function accuracyEvidence(configs,profile,task,minSamples=10){
  let safeConfigs,safeProfile;
  try{safeConfigs=snapshotRequest(configs,'invalid_accuracy_profile');safeProfile=snapshotRequest(profile,'invalid_accuracy_profile');}catch{throw fail();}
  if(!Array.isArray(safeConfigs)||!hasDenseEntries(safeConfigs)||safeConfigs.length<1||safeConfigs.length>100||safeConfigs.some(p=>!p||typeof p!=='object'||Array.isArray(p)||typeof p.id!=='string'||typeof p.model!=='string'))throw fail();
  if(!exact(safeProfile,['schemaVersion','task','caseCount','models'])||safeProfile.schemaVersion!==1||!tasks.includes(task)||safeProfile.task!==task||!int(safeProfile.caseCount,1,200)||!int(minSamples,10,200)||!Array.isArray(safeProfile.models)||safeProfile.models.length<1||safeProfile.models.length>6)throw fail();
  const seen=new Map();
  for(const m of safeProfile.models){
    if(!exact(m,['provider','model',...outcomes])||!providers.includes(m.provider)||!model(m.model)||!safeConfigs.some(p=>p.id===m.provider&&p.model===m.model)||outcomes.some(k=>!int(m[k],0,safeProfile.caseCount))||outcomes.reduce((n,k)=>n+m[k],0)!==safeProfile.caseCount)throw fail();
    const k=key(m.provider,m.model);if(seen.has(k))throw fail();seen.set(k,m);
  }
  const get=p=>seen.get(key(p.id,p.model));
  const eligible=p=>{const m=get(p);return m&&safeProfile.caseCount>=minSamples&&m.correct+m.incorrect+m.incomplete+m.error>=minSamples;};
  return {configs:safeConfigs,caseCount:safeProfile.caseCount,get,eligible};
}
// Select only fresh, whole batches of the requested stratum, newest first. A
// batch that would overflow RC89's 200-case bound ends selection: never pick
// and choose older small batches or truncate individual cases. Missing models
// in a selected batch contribute missing cases, not fictitious success.
export function freshEvidence(configs,timeline,task,difficulty,maxAgeDays,nowMs,minSamples=10,expectedAsOf){
  let source;
  try{source=snapshotRequest(timeline,'invalid_accuracy_profile');}catch{throw fail();}
  if(!exact(source,['schemaVersion','task','batches'])||source.schemaVersion!==1||source.task!==task||!tasks.includes(task)||!DIFFICULTIES.includes(difficulty)||!int(maxAgeDays,1,365)||!int(minSamples,10,200))throw fail();
  // Use one trusted host-clock snapshot for pricing, privacy and evidence. Reject
  // future batches even when another difficulty is selected or the batch is unused.
  if(!Number.isSafeInteger(nowMs)||nowMs<0||nowMs>253402300799999)throw Object.assign(new Error('invalid_time'),{code:'invalid_time'});
  const today=Math.floor(nowMs/DAY_MS)*DAY_MS;
  if(expectedAsOf!==undefined&&utcDay(expectedAsOf)!==today)throw Object.assign(new Error('evidence_day_changed'),{code:'evidence_day_changed'});
  const entries=timelineEntries(source.batches,['difficulty','evaluatedOn','profile']).map(({batch,day})=>{
    if(day>today)throw Object.assign(new Error('future_evidence'),{code:'future_evidence'});
    const evidence=accuracyEvidence(configs,batch.profile,task,minSamples);
    return {batch,day,evidence};
  });
  const tier=entries.filter(e=>e.batch.difficulty===difficulty);
  const current=tier.filter(e=>today-e.day<=maxAgeDays*DAY_MS).sort((a,b)=>b.day-a.day);
  if(!current.length)throw Object.assign(new Error('fresh_evidence_required'),{code:'fresh_evidence_required'});
  const selected=[];let count=0;
  for(const e of current){if(count+e.evidence.caseCount>200)break;selected.push(e);count+=e.evidence.caseCount;}
  const models=[];
  for(const p of selected[0].evidence.configs){
    if(!selected.some(e=>e.evidence.get(p)))continue;
    const row={provider:p.id,model:p.model,...Object.fromEntries(outcomes.map(k=>[k,0]))};
    for(const e of selected){const m=e.evidence.get(p);if(!m){row.missing+=e.evidence.caseCount;continue;}for(const k of outcomes)row[k]+=m[k];}
    models.push(row);
  }
  const profile={schemaVersion:1,task,caseCount:count,models};
  accuracyEvidence(configs,profile,task,minSamples);
  // Descriptive change between the two newest selected batches, only when both
  // meet sample minima. Do not turn point changes into a significance claim.
  const [latest,previous]=selected;
  const trend=previous?configs.flatMap(p=>{
    if(!latest.evidence.eligible(p)||!previous.evidence.eligible(p))return [];
    const a=latest.evidence.get(p),b=previous.evidence.get(p);
    return [{targetId:p.targetId,latestCorrect:a.correct,latestCases:latest.evidence.caseCount,
      previousCorrect:b.correct,previousCases:previous.evidence.caseCount,
      changePercentagePoints:Math.round((a.correct/latest.evidence.caseCount-b.correct/previous.evidence.caseCount)*10000)/100||0}];
  }):[];
  return {profile,freshness:{source:'caller_supplied_dated_batches',asOf:new Date(today).toISOString().slice(0,10),maxAgeDays,
    totalBatches:tier.length,expiredBatches:tier.length-current.length,eligibleDateBatches:current.length,
    selectedBatches:selected.map(e=>({evaluatedOn:e.batch.evaluatedOn,caseCount:e.evidence.caseCount})),
    excludedCaseLimitBatches:current.length-selected.length,caseCount:count,trend,
    disclaimer:'Dates, aggregate counts and labels are not authenticated. Whole-batch UTC freshness and descriptive point changes do not establish statistical significance or future accuracy.'}};
}
export function accuracyOrder(configs,profile,task,minSamples=10){
  const {configs:safeConfigs,get,eligible}=accuracyEvidence(configs,profile,task,minSamples);
  // Shared denominator; all missing, incomplete and failed cases count against accuracy.
  // Unsampled models keep their slots; equal observed accuracy preserves input order.
  const ranked=safeConfigs.filter(eligible).sort((a,b)=>get(b).correct-get(a).correct);
  let i=0;return safeConfigs.map(p=>eligible(p)?ranked[i++]:p);
}
if(isMainModule(import.meta.url)){try{const option=process.argv[2];if(process.argv.length!==2&&(process.argv.length!==3||!['--difficulty','--timeline'].includes(option)))throw fail();const inputBytes=await readInputBytes(process.stdin,16_000_000,()=>fail());const input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(inputBytes),{exactNumbers:true});console.log(JSON.stringify(option==='--timeline'?buildEvidenceTimeline(input):option==='--difficulty'?buildDifficultyProfiles(input):buildProfile(input),null,2));}catch{console.log(JSON.stringify({status:'error',error:'invalid_accuracy_profile'}));process.exitCode=1;}}
