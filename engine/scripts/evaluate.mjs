import {hasDenseEntries} from './dense-array.mjs';
import {readInputBytes} from './input-body.mjs';
import {isComplete} from './completion.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {EXECUTABLE_PROVIDER_IDS,PROVIDER_KEY_ENVS} from './providers.mjs';
import {snapshotRequest} from './request-data.mjs';
// Offline evaluation of explicitly supplied, labeled tasks and race reports.
// No network, code execution, model calls, or inference of reference answers.
import {pathToFileURL} from 'node:url';
import {validateCheck,verify} from './verify.mjs';
import {isMainModule} from './main-module.mjs';
const fail=()=>Object.assign(new Error('invalid_evaluation_input'),{code:'invalid_evaluation_input'});
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const exact=(x,keys)=>object(x)&&Object.keys(x).length===keys.length&&keys.every(k=>Object.hasOwn(x,k));
const id=x=>typeof x==='string'&&/^[a-z][a-z0-9_-]{0,39}$/.test(x);
const model=x=>typeof x==='string'&&/^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$/.test(x)&&!x.includes('..');
const providers=EXECUTABLE_PROVIDER_IDS;
const bounded=(x,max)=>typeof x==='string'&&x.trim().length>0&&x.length<=max;
const unique=xs=>new Set(xs).size===xs.length;
function reference(r){
  if(object(r)&&['number','exact-text'].includes(r.kind)){
    try{const c=validateCheck(r);if(c.kind==='number'&&Number.isInteger(c.expected)&&!Number.isSafeInteger(c.expected))throw fail();return c;}catch{throw fail();}
  }
  throw fail();
}
function outcome(r,ref){
  if(!r)return 'missing';
  if(r.status==='not_called')return 'notCalled';
  if(r.status==='error')return 'error';
  if(!isComplete(r)||!bounded(r.text,100000))return 'incomplete';
  const pass=verify(r.text,ref).passed===true;
  return pass?'correct':'incorrect';
}
const count=()=>({correct:0,incorrect:0,incomplete:0,error:0,notCalled:0,missing:0});
export function evaluate(input,env=process.env){
  let source;
  try{source=snapshotRequest(input,'invalid_evaluation_input');}catch{throw fail();}
  if(!exact(source,['cases','targets','runs'])||!Array.isArray(source.cases)||source.cases.length<1||source.cases.length>200||!Array.isArray(source.targets)||source.targets.length<1||source.targets.length>6||!Array.isArray(source.runs)||source.runs.length>source.cases.length)throw fail();
  const envValue=k=>{if(!env||typeof env!=='object')return undefined;const d=Object.getOwnPropertyDescriptor(env,k);return d&&Object.hasOwn(d,'value')&&typeof d.value==='string'?d.value:undefined;};
  const secrets=PROVIDER_KEY_ENVS.map(envValue).filter(v=>typeof v==='string'&&v.length);
  const safe=x=>!secrets.some(s=>x.includes(s));
  if(!hasDenseEntries(source.cases)||!hasDenseEntries(source.runs))throw fail();
  const targets=source.targets;
  if(!hasDenseEntries(targets)||targets.some(t=>!exact(t,['id','provider','model'])||!id(t.id)||!providers.includes(t.provider)||!model(t.model)||!safe(t.id)||!safe(t.model)||!safe(t.provider))||!unique(targets.map(t=>t.id))||!unique(targets.map(t=>JSON.stringify([t.provider,t.model]))))throw fail();
  const cases=new Map();
  for(const c of source.cases){if(!exact(c,['id','prompt','reference'])||!id(c.id)||!safe(c.id)||!bounded(c.prompt,24000)||cases.has(c.id))throw fail();cases.set(c.id,reference(c.reference));}
  const runs=new Map();
  for(const run of source.runs){
    if(!exact(run,['caseId','report'])||!cases.has(run.caseId)||runs.has(run.caseId)||!object(run.report)||!Array.isArray(run.report.results)||!hasDenseEntries(run.report.results)||run.report.results.length>targets.length)throw fail();
    const rows=new Map();
    for(const r of run.report.results){const t=object(r)?targets.find(t=>t.id===r.targetId):null;
      if(!t||rows.has(t.id)||r.provider!==t.provider||r.model!==t.model||!['ok','error','not_called'].includes(r.status)||r.status==='ok'&&(typeof r.text!=='string'||r.text.length>100000))throw fail();rows.set(t.id,r);}
    const selected=run.report.provisionalTargetId??null;
    if(selected!==null&&(!rows.has(selected)||rows.get(selected).status!=='ok'||!isComplete(rows.get(selected))||!bounded(rows.get(selected).text,100000)))throw fail();
    runs.set(run.caseId,{rows,selected});
  }
  const totals=targets.map(t=>({...t,...count()})),selection={correct:0,incorrect:0,noSelection:0,missingRun:0};
  const details=[];
  for(const [caseId,ref] of cases){const run=runs.get(caseId);const results=targets.map((t,i)=>{const status=outcome(run?.rows.get(t.id),ref);totals[i][status]++;return {targetId:t.id,status};});
    const chosen=run?.selected??null;const selectedStatus=!run?'missingRun':!chosen?'noSelection':results.find(r=>r.targetId===chosen).status;
    selection[selectedStatus]++;details.push({caseId,results,selectedTargetId:chosen,selectedStatus});}
  return {status:'evaluated',caseCount:cases.size,submittedRuns:runs.size,models:totals.map(t=>({...t,accuracyAllCases:t.correct/cases.size,accuracyComplete:t.correct+t.incorrect?t.correct/(t.correct+t.incorrect):null})),selection:{...selection,accuracyAllCases:selection.correct/cases.size},details,disclaimer:'User-labeled exact-text and numeric tasks only. Reports and case linkage are unauthenticated; custom endpoint identity is not verified. Missing, failed and incomplete results count against all-case accuracy. No general model quality or independent factual verification claim. No candidate text or prompts are included in output.'};
}
if(isMainModule(import.meta.url)){try{if(process.argv.length!==2)throw fail();const inputBytes=await readInputBytes(process.stdin,16_000_000,()=>fail());const x=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(inputBytes),{exactNumbers:true});console.log(JSON.stringify(evaluate(x),null,2));}catch{console.log(JSON.stringify({status:'error',error:'invalid_evaluation_input'}));process.exitCode=1;}}
