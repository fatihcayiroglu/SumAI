// Process-local, human-controlled workflow execution. No automatic approvals,
// model-generated control messages, persistent resume, or commercial accounting.
import {randomUUID} from 'node:crypto';
import {snapshotRequest,snapshotEnv} from './request-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
import {workflowPlan} from './workflow-plan.mjs';
import {race,validate,planDetails} from './race.mjs';
import {sumCosts} from './estimate.mjs';
import {containsCredential} from './credentials.mjs';
import {PROVIDER_KEY_ENVS,isLocalProvider} from './providers.mjs';
import {admitTargets,validatePrivacyPolicy} from './privacy-policy.mjs';
import {isComplete} from './completion.mjs';
import {readInputBytes} from './input-body.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {isMainModule} from './main-module.mjs';

const fail=(code='invalid_workflow_session')=>Object.assign(new Error(code),{code});
const exact=(x,keys)=>x!==null&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).length===keys.length&&keys.every(k=>Object.hasOwn(x,k));
const int=(x,min,max)=>Number.isSafeInteger(x)&&x>=min&&x<=max;
const id=x=>typeof x==='string'&&/^[a-z][a-z0-9_-]{0,39}$/.test(x);
const dense=x=>Array.isArray(x)&&hasDenseEntries(x);
const safeCode=e=>typeof e?.code==='string'&&/^[a-z_]{1,100}$/.test(e.code)?e.code:'workflow_stage_error';
const clone=x=>structuredClone(x);
const reservation=p=>({calls:p.limits.reservedOutputTokens/p.maxTokens,cloudCalls:p.plannedCloudCalls,outputTokens:p.limits.reservedOutputTokens});
const sumReservation=rs=>rs.reduce((a,b)=>({calls:a.calls+b.calls,cloudCalls:a.cloudCalls+b.cloudCalls,outputTokens:a.outputTokens+b.outputTokens}),{calls:0,cloudCalls:0,outputTokens:0});
function checkedTime(now){const t=now();if(!int(t,0,253402300799999))throw fail('invalid_time');return t;}
function reserve(details,limits,used=[],usedTerms=[]){
  if(details.some(x=>x.amounts===null))throw fail('workflow_missing_estimate');
  const reserved=sumReservation([...used,...details.map(d=>reservation(d.planned))]);
  if(reserved.calls>limits.maxCalls||reserved.cloudCalls>limits.maxCloudCalls||reserved.outputTokens>limits.maxOutputTokens)throw fail('workflow_limit_exceeded');
  const sum=sumCosts([...usedTerms,...details.flatMap(d=>d.amounts)],limits.estimatedBudgetUsd);
  if(sum.exceeds)throw fail('workflow_budget_exceeded');
  return {...reserved,estimatedUsd:sum.value};
}
function admitOrigin(source,destination,time){
  // Without explicit upstream cloud consent, data derived from that stage stays
  // local for this workflow. Every inherited privacy policy remains binding.
  if(source.allowCloud!==true&&destination.targets.some(t=>!isLocalProvider(t.provider)))throw fail('workflow_origin_cloud_not_approved');
  admitTargets(validatePrivacyPolicy(source.privacy),destination.targets.map(t=>({targetId:t.id,provider:t.provider})),time);
}
function prepareGraph(raw,environment,time){
  const input=snapshotRequest(raw,'invalid_workflow_session');
  if(!exact(input,['stages','limits','handoffs'])||!dense(input.handoffs)||input.handoffs.length>15)throw fail();
  const base=workflowPlan({stages:input.stages,limits:input.limits},environment,{now:()=>time});
  // Explicit target identities make the approval audience unambiguous, including
  // targets which routing will filter out. Legacy provider-only lists stay usable in race.
  if(input.stages.some(s=>!dense(s.request.targets)))throw fail('workflow_explicit_targets_required');
  const byId=new Map(input.stages.map(s=>[s.id,s]));
  const stages=base.stages.map(p=>byId.get(p.id));
  const keys=PROVIDER_KEY_ENVS.map(k=>environment[k]).filter(k=>typeof k==='string'&&k.length);
  const edges=new Set(),blockIds=new Map();
  for(const h of input.handoffs){
    if(!exact(h,['from','to','blockId','maxChars','allowedTargetIds'])||!id(h.from)||!id(h.to)||!id(h.blockId)||!int(h.maxChars,1,12000)||!dense(h.allowedTargetIds)||!byId.has(h.from)||!byId.has(h.to))throw fail();
    const r=byId.get(h.to).request;
    const edge=h.from+'\0'+h.to;
    if(edges.has(edge)||!byId.get(h.to).dependsOn.includes(h.from)||!r.context||r.context.approveTransfer!==true)throw fail('invalid_workflow_handoff');
    edges.add(edge);
    if(h.allowedTargetIds.length!==r.targets.length||new Set(h.allowedTargetIds).size!==r.targets.length||!r.targets.every(t=>h.allowedTargetIds.includes(t.id)))throw fail('workflow_handoff_audience_mismatch');
    const ids=blockIds.get(h.to)??new Set(r.context.blocks.map(b=>b.id));
    if(ids.has(h.blockId)||ids.size===24)throw fail('invalid_workflow_handoff');
    if(containsCredential(h.blockId,keys))throw fail('credential_in_input');
    ids.add(h.blockId);blockIds.set(h.to,ids);
  }
  const origins=new Map(),incoming=new Map();
  for(const s of stages){
    const hs=input.handoffs.filter(h=>h.to===s.id);
    incoming.set(s.id,hs);
    const inherited=new Set();
    for(const h of hs){inherited.add(h.from);for(const origin of origins.get(h.from))inherited.add(origin);}
    origins.set(s.id,inherited);
    // Check the whole graph before the first stage, including transitive data flows.
    for(const o of inherited)admitOrigin(byId.get(o).request,s.request,time);
  }
  return {input,base,stages,byId,origins,incoming,keys};
}

// The approval identifier binds a preview within this object, not a signature or
// identity check. A trusted host must present the exact prompt and full audience
// to a human, obtain consent, and never feed model output into approval methods.
export function createWorkflowSession(raw,options={}){
  return createSession(raw,options,null);
}
// Trusted local integration only. Checkpoint adapter is not a request/CLI field.
// The durable store authenticates and validates the restoration before calling this.
export function createCheckpointedWorkflowSession(raw,options,checkpoint){
  return createSession(raw,options,checkpoint);
}
function createSession(raw,{env=process.env,now=Date.now,fetcher=fetch}={},checkpoint){

  const environment=snapshotEnv(env);
  const graph=prepareGraph(raw,environment,checkedTime(now));
  const {input,stages,byId,origins,incoming}=graph;
  const keys=[...graph.keys,...(checkpoint?.secrets??[])];
  const restored=checkpoint?.restored;
  let index=restored?.index??0,state=restored?.state??'ready',reason=restored?.reason??null,pending=null;
  const used=restored?.used??[],terms=restored?.terms??[],outcomes=restored?.outcomes??[],outputs=restored?.outputs??new Map();
  const controller=new AbortController();
  const status=()=>({status:state,reason,nextStageId:state==='ready'||state==='awaiting_approval'?stages[index]?.id??null:null,
    reserved:{...sumReservation(used),estimatedUsd:sumCosts(terms).value},limits:clone(input.limits),stages:clone(outcomes),
    ...(checkpoint?{checkpoint:{durability:checkpoint.durability,scope:'single_workflow_journal'}}:{}),
    disclaimer:checkpoint?'Journal-backed estimated full-pool reservations are never refunded. Not a verified bill or account-wide quota; uncertain dispatch is not replayed.':'Process-local estimated full-pool reservations are never refunded. Not a verified bill, persistent quota or commercial entitlement.'});
  function terminate(s,r){state=s;reason=r;pending=null;outputs.clear();}
  function stop(){
    if(!['completed','blocked','stopped'].includes(state)){controller.abort();terminate('stopped','operator_stopped');}
    return status();
  }
  function build(){
    const time=checkedTime(now),stage=stages[index],request=clone(stage.request),received=[];
    for(const o of origins.get(stage.id))admitOrigin(byId.get(o).request,request,time);
    for(const h of incoming.get(stage.id)){
      const source=outputs.get(h.from);
      if(!source||!source.text.trim()||source.text.length>h.maxChars)throw fail('workflow_handoff_output_unavailable');
      if(containsCredential(source.text,keys))throw fail('credential_in_input');
      request.context.blocks.push({id:h.blockId,text:source.text,required:true,priority:100,dependsOn:[],allowedTargetIds:h.allowedTargetIds});
      received.push({from:h.from,blockId:h.blockId,sourceTargetId:source.targetId,characters:source.text.length});
    }
    const detail=planDetails(request,environment,{now:()=>time});
    const config=validate(request,environment,{now:()=>time});
    if(received.some(h=>!config.contextSummary?.selectedBlockIds.includes(h.blockId)))throw fail('workflow_handoff_not_selected');
    const future=stages.slice(index+1).map(s=>planDetails(s.request,environment,{now:()=>time}));
    const total=reserve([detail,...future],input.limits,used,terms);
    // No raw text in the ledger or initial plan. This preview intentionally contains
    // the exact outgoing text for the trusted host's human approval surface.
    const preview={stageId:stage.id,dependsOn:stage.dependsOn,approvedAudience:request.targets.map(t=>({targetId:t.id,provider:t.provider,model:t.model})),
      prompt:config.prompt,handoffs:received,planned:detail.planned,aggregateWithFutureBase:total};
    return {time,request,detail,preview};
  }
  function prepareNext(){
    if(!['ready','awaiting_approval'].includes(state))throw fail('workflow_not_ready');
    try{
      const candidate=build();
      pending={...candidate,approvalId:randomUUID()};
      state='awaiting_approval';
      return {status:state,approvalId:pending.approvalId,...clone(candidate.preview),requiresHandoffApproval:candidate.preview.handoffs.length>0};
    }catch(e){terminate('blocked',safeCode(e));return status();}
  }
  const samePlan=(left,right)=>JSON.stringify(left.preview)===JSON.stringify(right.preview)&&
    JSON.stringify(left.detail.amounts.map(x=>[String(x.n),x.scale]))===JSON.stringify(right.detail.amounts.map(x=>[String(x.n),x.scale]));
  async function approveNext(rawApproval){
    if(state!=='awaiting_approval'||!pending)throw fail('workflow_no_pending_approval');
    const approval=snapshotRequest(rawApproval,'invalid_workflow_approval');
    if(!exact(approval,['approvalId','approveExecution','approveHandoff'])||approval.approvalId!==pending.approvalId||approval.approveExecution!==true||typeof approval.approveHandoff!=='boolean'||approval.approveHandoff!==(pending.preview.handoffs.length>0))throw fail('invalid_workflow_approval');
    let current;
    try{current=build();}
    catch(e){terminate('blocked',safeCode(e));return status();}
    // Revalidate against today's rates/privacy/evidence and remaining reservations.
    // Require a new preview if any dispatch-affecting or displayed plan changed.
    if(!samePlan(current,pending)){
      pending=null;state='ready';return {status:'reapproval_required',reason:'workflow_plan_changed',stageId:stages[index].id};
    }
    pending=null;state='running';
    const stage=stages[index];
    const reserved=reservation(current.detail.planned),amounts=current.detail.amounts;let ticket,blocked=null;
    if(checkpoint){
      try{ticket=await checkpoint.reserve({index,stageId:stage.id,reservation:reserved,terms:amounts});}
      catch(e){terminate('blocked',safeCode(e));return status();}
      // Durable I/O can take time. Never send a changed or expired plan after
      // writing the reservation; keep that reservation even if no call follows.
      if(state!=='stopped'){
        try{const fresh=build();if(!samePlan(current,fresh))blocked='workflow_plan_changed_after_reservation';else current=fresh;}
        catch(e){blocked=safeCode(e);}
      }
    }
    used.push(reserved);terms.push(...amounts);
    async function finish(outcome,result=null){
      if(checkpoint){
        try{await checkpoint.finish(ticket,outcome,result);}
        catch(e){terminate('blocked',safeCode(e));return false;}
      }
      outcomes.push(outcome);return true;
    }
    async function halt(outcome,why){
      const done=await finish(outcome);
      if(done&&state!=='stopped')terminate('blocked',why);
      return status();
    }
    if(state==='stopped')return halt({id:stage.id,status:'stopped'},'operator_stopped');
    if(blocked)return halt({id:stage.id,status:'error',reason:blocked},blocked);
    let report;
    try{
      // Pin only validation time to the revalidated preview; deadlines/retries
      // continue using the actual host clock. Nothing can dispatch twice.
      report=await race(current.request,{env:environment,fetcher,now,validationNow:()=>current.time,signal:controller.signal});
    }catch(e){
      return halt({id:stage.id,status:'error',reason:safeCode(e)},safeCode(e));
    }
    if(state==='stopped')return halt({id:stage.id,status:'stopped'},'operator_stopped');
    const selected=report.results.find(r=>r.targetId===report.provisionalTargetId);
    if(!isComplete(selected)||typeof selected.text!=='string'||!selected.text.trim()||containsCredential(selected.text,keys)||
       !['not_requested','passed'].includes(report.verificationStatus)){
      return halt({id:stage.id,status:'no_complete_candidate'},'workflow_no_complete_candidate');
    }
    // Candidate is still provisional unless verified by a limited supplied check.
    // Never pass alternative outputs, raw reports or any model-controlled fields.
    const result={targetId:selected.targetId,provider:selected.provider,model:selected.model,text:selected.text,
      verificationStatus:report.verificationStatus,selectionStatus:'provisional_complete'};
    if(!await finish({id:stage.id,status:'completed',targetId:result.targetId,verificationStatus:result.verificationStatus},result))return status();
    index++;
    if(state!=='stopped'){
      if(input.handoffs.some(h=>h.from===stage.id))outputs.set(stage.id,result);
      if(index===stages.length)terminate('completed',null);else state='ready';
    }
    return {status:'stage_completed',stageId:stage.id,result:clone(result),session:status()};
  }
  return Object.freeze({initialPlan:clone({...graph.base,sessionHandoffs:input.handoffs,execution:'not_run',...(checkpoint?{checkpoint:{durability:checkpoint.durability,restoredStages:index,state}}:{})}),status,prepareNext,approveNext,stop});
}

// Local persistent-stdin protocol. Each LF-delimited JSON command is bounded,
// never interpreted as code, and produces a single JSON reply. A one-shot host
// without interactive stdin can use --plan only; do not simulate human approvals.
async function* commands(stream){
  let buffer=Buffer.alloc(0),size=0,count=0;
  for await(const chunk of stream){
    let start=0;
    while(start<chunk.length){
      const nl=chunk.indexOf(10,start),end=nl<0?chunk.length:nl;
      const next=size+end-start;if(next>512000)throw fail('input_too_large');
      if(next>buffer.length){const grown=Buffer.alloc(Math.min(512000,Math.max(4096,buffer.length*2,next)));buffer.copy(grown,0,0,size);buffer=grown;}
      chunk.copy(buffer,size,start,end);size=next;
      if(nl<0)break;
      if(++count>32)throw fail('workflow_command_limit');
      yield buffer.subarray(0,size);
      size=0;start=nl+1;
    }
  }
  if(size!==0)throw fail('workflow_incomplete_command');
}
function parse(bytes){try{return parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(bytes),{exactNumbers:true});}catch{throw fail('invalid_json_input');}}
async function main(){
  let session;
  try{
    if(process.argv.length!==3||!['--plan','--session'].includes(process.argv[2]))throw fail('invalid_cli_option');
    if(process.argv[2]==='--plan'){
      const input=parse(await readInputBytes(process.stdin,512000,()=>fail('input_too_large')));
      console.log(JSON.stringify(createWorkflowSession(input).initialPlan,null,2));return;
    }
    for await(const bytes of commands(process.stdin)){
      const c=parse(bytes);let reply;
      if(!session&&exact(c,['action','workflow'])&&c.action==='start'){
        session=createWorkflowSession(c.workflow);reply=session.initialPlan;
      }else if(session&&exact(c,['action'])&&c.action==='prepare')reply=session.prepareNext();
      else if(session&&exact(c,['action','approval'])&&c.action==='approve')reply=await session.approveNext(c.approval);
      else if(session&&exact(c,['action'])&&c.action==='status')reply=session.status();
      else if(session&&exact(c,['action'])&&c.action==='stop')reply=session.stop();
      else throw fail('invalid_workflow_command');
      console.log(JSON.stringify(reply));
      const s=session.status().status;
      if(['completed','stopped','blocked'].includes(s)){if(s==='blocked')process.exitCode=2;return;}
    }
    session?.stop();throw fail('workflow_session_closed');
  }catch(e){session?.stop();console.log(JSON.stringify({status:'error',error:safeCode(e)}));process.exitCode=1;}
}
if(isMainModule(import.meta.url))await main();
