import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,rm,readdir,readFile,writeFile,unlink,mkdir} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {randomBytes} from 'node:crypto';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {createDurableWorkflowSession} from '../scripts/workflow-journal.mjs';
import {syncDirectoryDurability} from '../scripts/atomic-storage.mjs';

const a={id:'a',provider:'ollama',model:'fixture-a'},b={id:'b',provider:'lmstudio',model:'fixture-b'},c={id:'c',provider:'openai',model:'fixture-c'};
const env={OPENAI_API_KEY:'fixture-provider-key-not-real'};
const clock=()=>Date.parse('2026-12-28T12:00:00Z');
const req=(target=a,over={})=>({prompt:'Private request data',targets:[target],allowCloud:false,maxTokens:32,...over});
const context={approveTransfer:true,inputBudgetTokens:5000,modelWindows:[{targetId:'b',contextTokens:8000}],blocks:[{id:'base',text:'Private base data',required:true,priority:1,dependsOn:[],allowedTargetIds:['b']}]};
const stage=(id,request,dependsOn=[])=>({id,request,dependsOn});
const limits={maxCalls:12,maxCloudCalls:6,maxOutputTokens:1000,estimatedBudgetUsd:1};
const pair=(handoff=true)=>({stages:[stage('review',req(b,handoff?{context:structuredClone(context)}:{}),['draft']),stage('draft',req())],limits:{...limits},handoffs:handoff?[{from:'draft',to:'review',blockId:'derived',maxChars:1000,allowedTargetIds:['b']}]:[]});
const single=()=>({stages:[stage('draft',req())],limits:{...limits},handoffs:[]});
const reply=(text='Private candidate text',finish='stop')=>Response.json({message:{content:text},done:true,done_reason:finish});
const chat=(text='42')=>Response.json({choices:[{message:{content:text},finish_reason:'stop'}],usage:{prompt_tokens:1,completion_tokens:1}});
const allow=p=>({approvalId:p.approvalId,approveExecution:true,approveHandoff:p.requiresHandoffApproval});
async function step(s){const p=s.prepareNext();assert.equal(p.status,'awaiting_approval');return s.approveNext(allow(p));}
async function fixture(fn){
  const directory=await mkdtemp(join(tmpdir(),'sumai-journal-')),key=randomBytes(32).toString('hex');
  try{await fn({directory,key,durability:'process_crash_only',now:clock,env,fetcher:()=>assert.fail('unexpected dispatch')});}
  finally{await rm(directory,{recursive:true,force:true});}
}
const create=(q,o,more={})=>createDurableWorkflowSession(q,{...o,mode:'create',...more});
const resume=(q,o,more={})=>createDurableWorkflowSession(q,{...o,mode:'resume',...more});
const rp=o=>join(o.directory,'stage-01-reservation.json'),op=o=>join(o.directory,'stage-01-outcome.json');
const allText=async o=>(await Promise.all((await readdir(o.directory)).filter(n=>n.endsWith('.json')).map(n=>readFile(join(o.directory,n),'utf8')))).join('\n');

test('initial journal and previews make no calls; no raw inputs, secrets or approval ID on disk',()=>fixture(async o=>{
  const s=await create(pair(),o);assert.equal(s.status().reserved.calls,0);
  const p=s.prepareNext();assert.equal(p.status,'awaiting_approval');assert.deepEqual(await readdir(o.directory),['workflow.json']);
  const text=await allText(o);for(const secret of ['Private request data','Private base data',env.OPENAI_API_KEY,o.key,p.approvalId])assert.ok(!text.includes(secret));
}));
test('pre-dispatch reservation is already published with full pool budget when transport begins',()=>fixture(async o=>{
  const q=single();q.stages[0].request.targets=[a,b];q.stages[0].request.mode='fallback';
  let calls=0;const s=await create(q,o,{fetcher:async()=>{
    calls++;const {payload:p}=JSON.parse(await readFile(rp(o),'utf8'));
    assert.deepEqual(p.reservation,{calls:2,cloudCalls:0,outputTokens:64});
    await assert.rejects(readFile(op(o)),/ENOENT/);return reply();
  }});
  assert.equal((await step(s)).session.status,'completed');assert.equal(calls,1);
  assert.equal(JSON.parse(await readFile(op(o),'utf8')).payload.outcome.status,'completed');
}));
test('resume completed prefix with exact supplied output and new human approval',()=>fixture(async o=>{
  const q=pair(),s=await create(q,o,{fetcher:async()=>reply()});
  const first=await step(s);assert.equal(first.result.text,'Private candidate text');
  const previous=s.prepareNext();s.stop();
  await assert.rejects(resume(q,o),/workflow_recovery_output_required/);
  await assert.rejects(resume(q,o,{recoveryOutputs:[{stageId:'draft',text:'Private candidate text altered'}]}),/workflow_recovery_output_mismatch/);
  let dispatched;const next=await resume(q,o,{recoveryOutputs:[{stageId:'draft',text:first.result.text}],fetcher:async(_,opts)=>{dispatched=JSON.parse(opts.body).messages[0].content;return chat();}});
  assert.equal(next.status().reserved.calls,1);const p=next.prepareNext();assert.notEqual(p.approvalId,previous.approvalId);
  assert.ok(p.prompt.includes(first.result.text));await assert.rejects(next.approveNext(allow(previous)),/invalid_workflow_approval/);
  const done=await next.approveNext(allow(p));assert.equal(done.session.status,'completed');assert.equal(done.session.reserved.calls,2);assert.equal(dispatched,p.prompt);
  const resumed=await resume(q,o);assert.equal(resumed.status().status,'completed');assert.equal(resumed.status().reserved.calls,2);
  for(const sensitive of [first.result.text,'Private request data','Private base data',o.key])assert.ok(!(await allText(o)).includes(sensitive));
}));
test('ordering-only dependency needs no recovered text and does not forward it',()=>fixture(async o=>{
  const q=pair(false),s=await create(q,o,{fetcher:async()=>reply()});await step(s);
  const next=await resume(q,o,{fetcher:async()=>chat()});
  const p=next.prepareNext();assert.equal(p.prompt,'Private request data');assert.equal(p.requiresHandoffApproval,false);
  assert.equal((await next.approveNext(allow(p))).session.status,'completed');
}));
test('two concurrent resumers of the same stage can dispatch at most once',()=>fixture(async o=>{
  const q=single();let calls=0;const fetcher=async()=>{calls++;return reply();};
  const s=await create(q,o,{fetcher}),t=await resume(q,o,{fetcher});
  const p=s.prepareNext(),v=t.prepareNext();const result=await Promise.all([s.approveNext(allow(p)),t.approveNext(allow(v))]);
  assert.equal(calls,1);assert.equal(result.filter(r=>r.status==='stage_completed').length,1);
  assert.equal(result.filter(r=>r.reason==='workflow_journal_conflict').length,1);
  assert.equal((await resume(q,o)).status().reserved.calls,1);
}));
test('reservation without outcome remains uncertain and cannot be replayed',()=>fixture(async o=>{
  const q=single(),s=await create(q,o,{fetcher:async()=>reply()});await step(s);
  await unlink(op(o));const next=await resume(q,o);
  assert.equal(next.status().reason,'workflow_dispatch_uncertain');assert.equal(next.status().reserved.calls,1);
  assert.equal(next.status().stages[0].status,'uncertain');assert.throws(()=>next.prepareNext(),/workflow_not_ready/);
}));
test('interrupted stage keeps its full reservation even after process restart',()=>fixture(async o=>{
  const q=single();
  let release;const entered=new Promise(r=>{release=r;});
  const s=await create(q,o,{fetcher:()=>{release();return new Promise(()=>{});}});
  const p=s.prepareNext(),running=s.approveNext(allow(p));await entered;
  const other=await resume(q,o);assert.equal(other.status().reason,'workflow_dispatch_uncertain');assert.equal(other.status().reserved.calls,1);
  s.stop();await running;
  const next=await resume(q,o);assert.equal(next.status().reason,'workflow_stage_stopped');assert.equal(next.status().reserved.calls,1);
}));
test('real child-process crash after reservation refuses replay in a fresh process-local session',()=>fixture(async o=>{
  const q=single();
  const moduleURL=new URL('../scripts/workflow-journal.mjs',import.meta.url).href;
  const code=`import {createDurableWorkflowSession} from ${JSON.stringify(moduleURL)};
const q=${JSON.stringify(q)};const options=JSON.parse(process.env.SUMAI_TEST_OPTIONS);
const s=await createDurableWorkflowSession(q,{...options,env:{},mode:'create',fetcher:()=>{console.log('dispatch-entered');return new Promise(()=>{});}});
const p=s.prepareNext();await s.approveNext({approvalId:p.approvalId,approveExecution:true,approveHandoff:false});`;
  const childEnv=Object.fromEntries(['PATH','Path','SystemRoot','SYSTEMROOT','WINDIR','TEMP','TMP','HOME','USERPROFILE'].filter(k=>process.env[k]!==undefined).map(k=>[k,process.env[k]]));
  childEnv.SUMAI_TEST_OPTIONS=JSON.stringify({directory:o.directory,key:o.key,durability:o.durability});
  const child=spawn(process.execPath,['--input-type=module','-e',code],{env:childEnv,stdio:['ignore','pipe','pipe']});
  const exited=new Promise((r,j)=>{child.once('error',j);child.once('close',r);});
  try{
    const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]();
    assert.equal((await lines.next()).value,'dispatch-entered');
    child.kill('SIGKILL');await exited;
    const recovered=await resume(q,{...o,env:{}});assert.equal(recovered.status().reason,'workflow_dispatch_uncertain');assert.equal(recovered.status().reserved.calls,1);
    assert.throws(()=>recovered.prepareNext(),/workflow_not_ready/);
  }finally{child.kill();}
}));
test('failed and truncated calls are terminal, never refunded across reopen',()=>fixture(async o=>{
  const q=pair();const s=await create(q,o,{fetcher:async()=>reply('truncated','length')});
  const r=await step(s);assert.equal(r.reason,'workflow_no_complete_candidate');
  const next=await resume(q,o);assert.equal(next.status().reason,'workflow_no_complete_candidate');assert.equal(next.status().reserved.calls,1);
}));
test('different request, rates, providers, key or durability cannot reset/reuse a journal',()=>fixture(async o=>{
  const q=single();await create(q,o);
  const modified=single();modified.stages[0].request.prompt='different';
  await assert.rejects(resume(modified,o),/workflow_journal_binding_mismatch/);
  await assert.rejects(resume(q,o,{env:{...env,OPENAI_API_KEY:'rotated'}}),/workflow_journal_binding_mismatch/);
  await assert.rejects(resume(q,o,{key:randomBytes(32).toString('hex')}),/workflow_journal_authentication_failed/);
  await assert.rejects(resume(q,o,{durability:'strict'}),/workflow_journal_binding_mismatch/);
  await assert.rejects(create(q,o),/workflow_journal_directory_not_empty/);
}));
test('missing manifest on resume or nonempty directory on create never opens a new budget',()=>fixture(async o=>{
  const q=single();await assert.rejects(resume(q,o),/workflow_journal_missing/);
  await writeFile(join(o.directory,'unrelated.txt'),'keep');
  await assert.rejects(create(q,o),/workflow_journal_directory_not_empty/);
}));
test('HMAC rejects edited outcome or reservation even if well-formed JSON',()=>fixture(async o=>{
  const q=single(),s=await create(q,o,{fetcher:async()=>reply()});await step(s);
  const raw=JSON.parse(await readFile(rp(o),'utf8'));raw.payload.reservation.calls=0;await writeFile(rp(o),JSON.stringify(raw));
  await assert.rejects(resume(q,o),/workflow_journal_authentication_failed/);
}));
test('missing earlier reservation with a later outcome is corruption, not a fresh stage',()=>fixture(async o=>{
  const q=single(),s=await create(q,o,{fetcher:async()=>reply()});await step(s);
  await unlink(rp(o));await assert.rejects(resume(q,o),/workflow_journal_corrupt/);
}));
test('authenticated records from another workflow journal cannot be transplanted',()=>fixture(async o=>{
  const q=single(),s=await create(q,o,{fetcher:async()=>reply()});await step(s);
  const dir2=await mkdtemp(join(tmpdir(),'sumai-journal-other-'));
  try{
    const other={...o,directory:dir2};await create(q,other);
    await writeFile(rp(other),await readFile(rp(o)));await assert.rejects(resume(q,other),/workflow_journal_corrupt/);
  }finally{await rm(dir2,{recursive:true,force:true});}
}));
test('malformed, oversized or non-regular record refuses without dispatch',()=>fixture(async o=>{
  const q=single();await create(q,o);
  await writeFile(rp(o),'x'.repeat(33000));await assert.rejects(resume(q,o),/workflow_journal_unsafe_record/);
  await unlink(rp(o));await mkdir(rp(o));await assert.rejects(resume(q,o),/workflow_journal_unsafe_record/);
}));
test('journal-key material is rejected before dispatch and never released as a result',()=>fixture(async o=>{
  const q=single();q.stages[0].request.prompt=o.key;await assert.rejects(create(q,o),/workflow_journal_key_in_input/);
  const s=await create(single(),o,{fetcher:async()=>reply(o.key)});
  const r=await step(s);assert.equal(r.reason,'workflow_no_complete_candidate');assert.ok(!JSON.stringify(r).includes(o.key));assert.ok(!(await allText(o)).includes(o.key));
}));
test('explicit process-crash-only mode cannot be used for a cloud target',()=>fixture(async o=>{
  const q=single();q.stages[0].request=req(c,{allowCloud:true,rates:{c:{inputUsdPerMillion:1,outputUsdPerMillion:2}}});
  await assert.rejects(create(q,o),/workflow_journal_local_only/);assert.deepEqual(await readdir(o.directory),[]);
}));
test('strict directory durability permits priced cloud reservations only when directory sync is supported',()=>fixture(async o=>{
  const q=single();q.stages[0].request=req(c,{allowCloud:true,rates:{c:{inputUsdPerMillion:0.1,outputUsdPerMillion:0.2}}});
  const support=await syncDirectoryDurability(o.directory);
  if(support.status!=='synced'){
    await assert.rejects(create(q,o,{durability:'strict'}),/workflow_journal_durability_unconfirmed/);return;
  }
  const s=await create(q,o,{durability:'strict',fetcher:async()=>chat()});
  const r=await step(s);assert.equal(r.session.status,'completed');assert.ok(r.session.reserved.estimatedUsd>0);
  const next=await resume(q,o,{durability:'strict'});assert.deepEqual(next.status().reserved,r.session.reserved);
}));
test('cloud exact decimal terms and earlier reservations still constrain a derived receiving stage',()=>fixture(async o=>{
  const support=await syncDirectoryDurability(o.directory);
  const q=pair();q.stages[0].request=req(c,{allowCloud:true,rates:{c:{inputUsdPerMillion:10,outputUsdPerMillion:10}},context:{...structuredClone(context),modelWindows:[{targetId:'c',contextTokens:8000}],blocks:[{...context.blocks[0],allowedTargetIds:['c']}]}});
  q.stages[1].request=req(c,{allowCloud:true,rates:{c:{inputUsdPerMillion:10,outputUsdPerMillion:10}}});q.handoffs[0].allowedTargetIds=['c'];
  // Set an aggregate cap which covers the base input, not a large dynamic handoff.
  const {createWorkflowSession}=await import('../scripts/workflow-session.mjs');
  q.limits.estimatedBudgetUsd=createWorkflowSession(q,{env,now:clock}).initialPlan.reservation.estimatedUsd;
  if(support.status!=='synced'){await assert.rejects(create(q,o,{durability:'strict'}),/workflow_journal_durability_unconfirmed/);return;}
  const s=await create(q,o,{durability:'strict',fetcher:async()=>chat('x'.repeat(60))});const first=await step(s);
  const next=await resume(q,o,{durability:'strict',recoveryOutputs:[{stageId:'draft',text:first.result.text}]});
  const p=next.prepareNext();assert.equal(p.reason,'workflow_budget_exceeded');assert.equal(p.reserved.calls,1);assert.equal(p.reserved.cloudCalls,1);assert.equal(p.reserved.estimatedUsd,first.session.reserved.estimatedUsd);assert.ok(p.reserved.estimatedUsd>0);
}));
test('failure publishing completion after dispatch never returns a replayable successful result',()=>fixture(async o=>{
  const q=single(),s=await create(q,o,{fetcher:async()=>{await mkdir(op(o));return reply();}});
  const r=await step(s);assert.equal(r.status,'blocked');assert.equal(r.reserved.calls,1);assert.ok(!JSON.stringify(r).includes('Private candidate text'));
  await rm(op(o),{recursive:true});assert.equal((await resume(q,o)).status().reason,'workflow_dispatch_uncertain');
}));
test('journal accepts JSON key order changes, not non-JSON controls or altered recovery output',()=>fixture(async o=>{
  const q=single();await create(q,o);
  assert.equal((await resume({handoffs:q.handoffs,limits:q.limits,stages:q.stages},o)).status().status,'ready');
  const changed=single();changed.stages[0].request.context=undefined;
  await assert.rejects(resume(changed,o),/workflow_journal_non_json/);
}));

test('dated plan change during journal publication consumes reservation but never dispatches',()=>fixture(async o=>{
  const q=single();q.stages[0].request.routing={policy:'difficulty-adaptive',task:'math',difficulty:'simple',minAccuracyPercent:80,evidenceTimeline:{schemaVersion:1,task:'math',batches:[{difficulty:'simple',evaluatedOn:'2026-12-27',profile:{schemaVersion:1,task:'math',caseCount:100,models:[{provider:'ollama',model:'fixture-a',correct:100,incorrect:0,incomplete:0,error:0,notCalled:0,missing:0}]}}]},maxEvidenceAgeDays:30};
  const now=()=>clock()+(existsSync(rp(o))?86400000:0);
  const s=await create(q,o,{now});const r=await step(s);
  assert.equal(r.reason,'workflow_plan_changed_after_reservation');assert.equal(r.reserved.calls,1);
  const next=await resume(q,o,{now});assert.equal(next.status().reason,'workflow_plan_changed_after_reservation');assert.equal(next.status().reserved.calls,1);
}));
test('valid journal outcome never authenticates a guessed recovered candidate',()=>fixture(async o=>{
  const q=pair(),s=await create(q,o,{fetcher:async()=>reply('42')});await step(s);
  const result=JSON.parse(await readFile(op(o),'utf8')).payload.result;
  assert.equal(Object.hasOwn(result,'text'),false);assert.match(result.textMac,/^[a-f0-9]{64}$/);
  await assert.rejects(resume(q,o,{recoveryOutputs:[{stageId:'draft',text:'43'}]}),/workflow_recovery_output_mismatch/);
  const next=await resume(q,o,{recoveryOutputs:[{stageId:'draft',text:'42'}]});
  assert.equal(next.initialPlan.checkpoint.restoredStages,1);
  assert.equal(next.prepareNext().requiresHandoffApproval,true);
}));
