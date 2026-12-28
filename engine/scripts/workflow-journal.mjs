// Local trusted-host checkpoint journal. Each reservation is published exclusively
// before dispatch. An unknown outcome is terminal: no automatic replay/refund.
// No prompts, responses, provider credentials or journal key are stored on disk.
import {createHmac,randomUUID,timingSafeEqual} from 'node:crypto';
import {constants} from 'node:fs';
import {lstat,open,readdir} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {publishAtomicFile,syncDirectoryDurability} from './atomic-storage.mjs';
import {snapshotRequest,snapshotEnv} from './request-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
import {createWorkflowSession,createCheckpointedWorkflowSession} from './workflow-session.mjs';
import {PROVIDER_KEY_ENVS,isLocalProvider} from './providers.mjs';
import {containsCredential} from './credentials.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {sumCosts} from './estimate.mjs';

const fail=(code='invalid_workflow_journal')=>Object.assign(new Error(code),{code});
const exact=(x,keys)=>x!==null&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).length===keys.length&&keys.every(k=>Object.hasOwn(x,k));
const int=(x,min,max)=>Number.isSafeInteger(x)&&x>=min&&x<=max;
const hex=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
const uuid=x=>typeof x==='string'&&/^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.test(x);
const safeReason=x=>typeof x==='string'&&/^[a-z_]{1,100}$/.test(x);
const MAX_RECORD_BYTES=32768;
const files=(directory,index)=>({reservation:join(directory,'stage-'+String(index+1).padStart(2,'0')+'-reservation.json'),outcome:join(directory,'stage-'+String(index+1).padStart(2,'0')+'-outcome.json')});

// Canonical JSON with sorted object keys; distinguishes all valid JSON text
// values (including unpaired UTF-16 surrogates via JSON escapes). Non-JSON
// programmatic values are refused rather than silently omitted/coerced.
function canonical(x){
  if(x===null||typeof x==='boolean'||typeof x==='string')return JSON.stringify(x);
  if(typeof x==='number'&&Number.isFinite(x)&&!Object.is(x,-0))return JSON.stringify(x);
  if(Array.isArray(x)&&hasDenseEntries(x))return '['+x.map(canonical).join(',')+']';
  if(x!==null&&typeof x==='object'&&!Array.isArray(x))return '{'+Object.keys(x).sort().map(k=>JSON.stringify(k)+':'+canonical(x[k])).join(',')+'}';
  throw fail('workflow_journal_non_json');
}
const mac=(key,domain,value)=>createHmac('sha256',key).update('sumai-workflow-journal-v1\0'+domain+'\0').update(canonical(value),'utf8').digest('hex');
const equal=(a,b)=>hex(a)&&hex(b)&&timingSafeEqual(Buffer.from(a,'hex'),Buffer.from(b,'hex'));
function envelope(key,payload){return {payload,mac:mac(key,'record',payload)};}
function decode(key,bytes){
  let raw;
  try{raw=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(bytes),{exactNumbers:true});}
  catch{throw fail('workflow_journal_corrupt');}
  if(!exact(raw,['payload','mac'])||!equal(raw.mac,mac(key,'record',raw.payload)))throw fail('workflow_journal_authentication_failed');
  return raw;
}
async function readRecord(path,key){
  let st;
  try{st=await lstat(path);}catch(e){if(e?.code==='ENOENT')return null;throw fail('workflow_journal_read_failed');}
  if(!st.isFile()||st.isSymbolicLink()||st.size>MAX_RECORD_BYTES||st.size<1)throw fail('workflow_journal_unsafe_record');
  let handle;
  try{
    handle=await open(path,constants.O_RDONLY|(constants.O_NOFOLLOW??0)|(constants.O_NONBLOCK??0));
    const actual=await handle.stat();
    if(!actual.isFile()||actual.size!==st.size||actual.dev!==st.dev||actual.ino!==st.ino)throw fail('workflow_journal_unsafe_record');
    const bytes=Buffer.alloc(MAX_RECORD_BYTES+1);let used=0;
    while(used<bytes.length){const {bytesRead}=await handle.read(bytes,used,bytes.length-used,null);if(!bytesRead)break;used+=bytesRead;}
    if(used!==st.size||used>MAX_RECORD_BYTES)throw fail('workflow_journal_unsafe_record');
    return decode(key,bytes.subarray(0,used));
  }catch(e){if(typeof e?.code==='string'&&e.code.startsWith('workflow_journal_'))throw e;throw fail('workflow_journal_read_failed');}
  finally{if(handle)await handle.close().catch(()=>{});}
}
async function publish(path,key,payload,durability){
  const data=envelope(key,payload),text=canonical(data)+'\n';
  if(Buffer.byteLength(text,'utf8')>MAX_RECORD_BYTES)throw fail('workflow_journal_record_too_large');
  let result;
  try{result=await publishAtomicFile(path,text,{purpose:'workflow',mode:0o600,requireExclusive:true,linkFallback:false});}
  catch(e){throw fail(e?.code==='EEXIST'?'workflow_journal_conflict':'workflow_journal_write_failed');}
  // Publication may have succeeded even if synchronization failed. Never retry
  // the publication or dispatch from this session; inspect the journal again.
  if(!result.exclusive||!result.durability.contentSynced||
     (result.durability.directory!=='synced'&&(durability==='strict'||result.durability.directory!=='unsupported')))throw fail('workflow_journal_durability_unconfirmed');
  return data;
}
function expectRecord(data,manifest,index,stageId,kind){
  const p=data.payload;
  if(p?.schemaVersion!==1||p.journalId!==manifest.journalId||p.index!==index||p.stageId!==stageId||p.kind!==kind)throw fail('workflow_journal_corrupt');
  return p;
}
function expectedReservation(planned){return {calls:planned.limits.reservedOutputTokens/planned.maxTokens,cloudCalls:planned.plannedCloudCalls,outputTokens:planned.limits.reservedOutputTokens};}
function fromTerms(raw){
  if(!Array.isArray(raw)||!hasDenseEntries(raw)||raw.length>12||raw.some(t=>!exact(t,['n','scale'])||typeof t.n!=='string'||! /^(0|[1-9][0-9]{0,63})$/.test(t.n)||!int(t.scale,-330,0)))throw fail('workflow_journal_corrupt');
  return raw.map(t=>({n:BigInt(t.n),scale:t.scale}));
}
function validateReservation(p,planned){
  const expected=expectedReservation(planned);
  if(!exact(p,['schemaVersion','journalId','index','stageId','kind','reservation','terms'])||
    !exact(p.reservation,['calls','cloudCalls','outputTokens'])||Object.keys(expected).some(k=>p.reservation[k]!==expected[k]))throw fail('workflow_journal_corrupt');
  const terms=fromTerms(p.terms);
  if(expected.cloudCalls===0&&terms.length!==0||expected.cloudCalls>0&&terms.length<2)throw fail('workflow_journal_corrupt');
  return terms;
}
function validateOutcome(p,reservation,request){
  if(!exact(p,['schemaVersion','journalId','index','stageId','kind','reservationMac','outcome','result'])||!equal(p.reservationMac,reservation.mac)||p.outcome?.id!==p.stageId)throw fail('workflow_journal_corrupt');
  const o=p.outcome,r=p.result;
  if(o.status==='completed'){
    if(!exact(o,['id','status','targetId','verificationStatus'])||!exact(r,['targetId','provider','model','verificationStatus','textMac'])||
      r.targetId!==o.targetId||r.verificationStatus!==o.verificationStatus||!hex(r.textMac)||
      !request.targets.some(t=>t.id===r.targetId&&t.provider===r.provider&&t.model===r.model)||
      r.verificationStatus!==(request.check===undefined?'not_requested':'passed'))throw fail('workflow_journal_corrupt');
  }else if(r!==null||!((['stopped','no_complete_candidate'].includes(o.status)&&exact(o,['id','status']))||
    (o.status==='error'&&exact(o,['id','status','reason'])&&safeReason(o.reason))))throw fail('workflow_journal_corrupt');
  return o;
}
const outputMac=(key,journalId,index,stageId,text)=>mac(key,'output',{journalId,index,stageId,text});
function validateRecovery(raw){
  const list=snapshotRequest(raw,'invalid_workflow_recovery');
  if(!Array.isArray(list)||!hasDenseEntries(list)||list.length>6||
     list.some(x=>!exact(x,['stageId','text'])||typeof x.stageId!=='string'||! /^[a-z][a-z0-9_-]{0,39}$/.test(x.stageId)||typeof x.text!=='string'||!x.text.trim()||x.text.length>100000)||
     new Set(list.map(x=>x.stageId)).size!==list.length)throw fail('invalid_workflow_recovery');
  return list;
}
async function loadPrefix(directory,key,manifest,workflow,plan,recovery,secrets){
  const ordered=plan.stages,requests=new Map(workflow.stages.map(s=>[s.id,s.request]));
  const used=[],terms=[],outcomes=[],outputs=new Map(),completed=new Map();
  let index=0,state='ready',reason=null,ended=false;
  // Inspect all six possible slots. Unexpected later records or gaps are corrupt,
  // not an opportunity to begin a fresh workflow with reset budget.
  for(let i=0;i<6;i++){
    const paths=files(directory,i);
    const r=await readRecord(paths.reservation,key),o=await readRecord(paths.outcome,key);
    if(i>=ordered.length||ended){if(r||o)throw fail('workflow_journal_corrupt');continue;}
    if(!r){if(o)throw fail('workflow_journal_corrupt');ended=true;continue;}
    const stage=ordered[i];
    const rp=expectRecord(r,manifest,i,stage.id,'reservation');
    terms.push(...validateReservation(rp,stage.planned));used.push(rp.reservation);
    if(!o){outcomes.push({id:stage.id,status:'uncertain'});state='blocked';reason='workflow_dispatch_uncertain';ended=true;continue;}
    const op=expectRecord(o,manifest,i,stage.id,'outcome'),summary=validateOutcome(op,r,requests.get(stage.id));
    outcomes.push(summary);
    if(summary.status!=='completed'){
      state='blocked';reason=summary.status==='error'?summary.reason:summary.status==='stopped'?'workflow_stage_stopped':'workflow_no_complete_candidate';
      ended=true;continue;
    }
    completed.set(stage.id,{index:i,result:op.result});index++;
  }
  const total=used.reduce((a,b)=>({calls:a.calls+b.calls,cloudCalls:a.cloudCalls+b.cloudCalls,outputTokens:a.outputTokens+b.outputTokens}),{calls:0,cloudCalls:0,outputTokens:0});
  if(total.calls>workflow.limits.maxCalls||total.cloudCalls>workflow.limits.maxCloudCalls||total.outputTokens>workflow.limits.maxOutputTokens||sumCosts(terms,workflow.limits.estimatedBudgetUsd).exceeds)throw fail('workflow_journal_budget_corrupt');
  if(state==='ready'&&index===ordered.length)state='completed';
  const future=new Set(ordered.slice(index).map(s=>s.id));
  const required=new Set(state==='ready'?workflow.handoffs.filter(h=>completed.has(h.from)&&future.has(h.to)).map(h=>h.from):[]);
  for(const x of recovery){
    const previous=completed.get(x.stageId);
    if(!required.has(x.stageId)||!previous||containsCredential(x.text,secrets)||
       !equal(previous.result.textMac,outputMac(key,manifest.journalId,previous.index,x.stageId,x.text)))throw fail('workflow_recovery_output_mismatch');
    const {textMac,...result}=previous.result;
    outputs.set(x.stageId,{...result,text:x.text,selectionStatus:'provisional_complete'});
  }
  if([...required].some(id=>!outputs.has(id)))throw fail('workflow_recovery_output_required');
  return {index,state,reason,used,terms,outcomes,outputs};
}

// Explicit create/resume in a dedicated, existing private directory on a local
// stable filesystem. The caller retains the independent 256-bit key securely;
// this is not rollback protection against a party controlling the directory/key.
export async function createDurableWorkflowSession(raw,{directory,key,mode,durability='strict',recoveryOutputs=[],env=process.env,now=Date.now,fetcher=fetch}={}){
  if(typeof directory!=='string'||!directory||directory.includes('\0')||!hex(key)||!['create','resume'].includes(mode)||!['strict','process_crash_only'].includes(durability))throw fail();
  const workflow=snapshotRequest(raw,'invalid_workflow_journal'),environment=snapshotEnv(env),recovery=validateRecovery(recoveryOutputs);
  const workflowText=canonical(workflow);
  if(Buffer.byteLength(workflowText,'utf8')>512000)throw fail('workflow_journal_input_too_large');
  const envKeys=[...PROVIDER_KEY_ENVS,'SUMAI_CUSTOM_ENDPOINT','SUMAI_CUSTOM_TRUSTED_HOST'];
  const providerSecrets=PROVIDER_KEY_ENVS.map(k=>environment[k]).filter(k=>typeof k==='string'&&k.length);
  if(providerSecrets.includes(key)||containsCredential(workflowText,[key]))throw fail('workflow_journal_key_in_input');
  const hmacKey=Buffer.from(key,'hex');
  const binding=mac(hmacKey,'workflow',{workflow,configuration:envKeys.map(k=>[k,typeof environment[k]==='string'?environment[k]:null])});
  const opts={env:environment,now,fetcher};
  const plan=createWorkflowSession(workflow,opts).initialPlan;
  // Without directory fsync the stronger crash-durability claim is unavailable.
  // Only local-only workflows can explicitly choose the process-crash-only mode.
  if(durability==='process_crash_only'&&workflow.stages.some(s=>s.request.targets.some(t=>!isLocalProvider(t.provider))))throw fail('workflow_journal_local_only');
  directory=resolve(directory);
  let dir;
  try{dir=await lstat(directory);}catch{throw fail('workflow_journal_directory_missing');}
  if(!dir.isDirectory()||dir.isSymbolicLink())throw fail('workflow_journal_unsafe_directory');
  const path=join(directory,'workflow.json');let manifest;
  if(mode==='create'){
    if(recovery.length)throw fail('invalid_workflow_recovery');
    if((await readdir(directory)).length!==0)throw fail('workflow_journal_directory_not_empty');
    manifest={schemaVersion:1,kind:'workflow',journalId:randomUUID(),binding,durability,stageCount:plan.stages.length};
    await publish(path,hmacKey,manifest,durability);
  }else{
    const record=await readRecord(path,hmacKey);if(!record)throw fail('workflow_journal_missing');
    manifest=record.payload;
    if(!exact(manifest,['schemaVersion','kind','journalId','binding','durability','stageCount'])||manifest.schemaVersion!==1||manifest.kind!=='workflow'||!uuid(manifest.journalId)||manifest.stageCount!==plan.stages.length)throw fail('workflow_journal_corrupt');
    if(!equal(manifest.binding,binding)||manifest.durability!==durability)throw fail('workflow_journal_binding_mismatch');
    const sync=await syncDirectoryDurability(directory);
    if(sync.status!=='synced'&&(durability==='strict'||sync.status!=='unsupported'))throw fail('workflow_journal_durability_unconfirmed');
  }
  const restored=await loadPrefix(directory,hmacKey,manifest,workflow,plan,recovery,[...providerSecrets,key]);
  // Exclusive reservation filenames are the cross-process contention boundary.
  // A concurrent resumer can see stale metadata, but cannot dispatch twice.
  const adapter={restored,durability,secrets:[key],
    async reserve({index,stageId,reservation,terms}){
      const payload={schemaVersion:1,journalId:manifest.journalId,index,stageId,kind:'reservation',reservation,terms:terms.map(t=>({n:String(t.n),scale:t.scale}))};
      return publish(files(directory,index).reservation,hmacKey,payload,durability);
    },
    async finish(ticket,outcome,result){
      const {index,stageId}=ticket.payload;
      const recorded=result?{targetId:result.targetId,provider:result.provider,model:result.model,verificationStatus:result.verificationStatus,textMac:outputMac(hmacKey,manifest.journalId,index,stageId,result.text)}:null;
      const payload={schemaVersion:1,journalId:manifest.journalId,index,stageId,kind:'outcome',reservationMac:ticket.mac,outcome,result:recorded};
      await publish(files(directory,index).outcome,hmacKey,payload,durability);
    }
  };
  return createCheckpointedWorkflowSession(workflow,opts,adapter);
}
