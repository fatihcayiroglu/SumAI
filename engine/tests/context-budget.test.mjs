import test from 'node:test';
import assert from 'node:assert/strict';
import {plan,race} from '../scripts/race.mjs';
import {packContext,assumedPromptTokens} from '../scripts/context-budget.mjs';
import {workflowPlan} from '../scripts/workflow-plan.mjs';
import {combinedPlan} from '../scripts/combined.mjs';
import {commercialTaskPlan} from '../scripts/task-orchestrator.mjs';

const targets=[{id:'a',provider:'openai',model:'fixture-cloud'},{id:'b',provider:'ollama',model:'fixture-local'}];
const ids=['a','b'];
const configs=targets.map(t=>({id:t.provider,targetId:t.id,model:t.model}));
const env={OPENAI_API_KEY:'fixture-secret-not-real'};
const rate={inputUsdPerMillion:1,outputUsdPerMillion:2};
const block=(id,text,required=false,priority=1,dependsOn=[],allowedTargetIds=ids)=>({id,text,required,priority,dependsOn,allowedTargetIds});
const ctx=(blocks,over={})=>({approveTransfer:true,inputBudgetTokens:2000,modelWindows:ids.map(targetId=>({targetId,contextTokens:4000})),blocks,...over});
const req=(context,rest={})=>({prompt:'Answer 42',targets,allowCloud:true,maxTokens:32,rates:{a:rate},mode:'fallback',context,...rest});
const chat=(text='42')=>Response.json({choices:[{message:{content:text},finish_reason:'stop'}],usage:{prompt_tokens:1,completion_tokens:1}});
const local=(text='42')=>Response.json({message:{content:text},done:true,done_reason:'stop'});
const jsonPayload=s=>JSON.parse(s.slice(s.indexOf('\nDATA:\n')+7));
const choose=(blocks,over={})=>packContext('Answer 42',ctx(blocks,over),configs,32,[env.OPENAI_API_KEY]);
const staticReq=(p='42',rest={})=>({prompt:p,targets:[targets[0]],allowCloud:true,rates:{a:rate},maxTokens:16,...rest});
const stage=(id,request,dependsOn=[])=>({id,request,dependsOn});
const wf=(stages,limits={})=>({stages,limits:{maxCalls:20,maxCloudCalls:20,maxOutputTokens:20000,estimatedBudgetUsd:1,...limits}});
const fixedNow=()=>Date.parse('2026-12-27T12:00:00Z');

test('required blocks and their transitive dependencies are retained exactly in original order',()=>{
  const blocks=[block('third','third',true,1,['second']),block('first','first',false,1),block('second','second',false,1,['first'])];
  const p=choose(blocks);
  assert.deepEqual(p.summary.selectedBlockIds,['third','first','second']);
  assert.deepEqual(jsonPayload(p.prompt),{task:'Answer 42',context:blocks.map(({id,text})=>({id,text}))});
});
test('greedy priority packing respects the budget, retains required text, omits complete optional blocks',()=>{
  const required=block('core','must keep',true),high=block('high','H'.repeat(80),false,90),low=block('low','L'.repeat(100),false,1);
  const cap=choose([required,high]).summary.assumedInputTokens;
  const p=choose([required,low,high],{inputBudgetTokens:cap});
  assert.deepEqual(p.summary.selectedBlockIds,['core','high']);
  assert.deepEqual(p.summary.omittedBlocks,[{id:'low',reason:'input_budget'}]);
  assert.equal(p.summary.assumedInputTokens,cap);
});
test('equal priorities preserve caller order at a tight cap',()=>{
  const a=block('aa','a'.repeat(60),false,5),b=block('bb','b'.repeat(60),false,5);
  const cap=choose([a]).summary.assumedInputTokens;
  const p=choose([b,a],{inputBudgetTokens:cap});
  assert.deepEqual(p.summary.selectedBlockIds,['bb']);
});
test('optional closure is atomic, not a partial handoff',()=>{
  const dependency=block('dep','d'.repeat(100),false,1),candidate=block('optional','x'.repeat(200),false,99,['dep']);
  const cap=choose([dependency]).summary.assumedInputTokens;
  const p=choose([candidate,dependency],{inputBudgetTokens:cap});
  assert.deepEqual(p.summary.selectedBlockIds,['dep']);
  assert.deepEqual(p.summary.omittedBlocks,[{id:'optional',reason:'input_budget'}]);
});
test('narrowest declared model window minus requested output is binding',()=>{
  const content=block('info','I'.repeat(200),false,80);
  const needed=choose([content]).summary.assumedInputTokens;
  const windows=[{targetId:'a',contextTokens:9000},{targetId:'b',contextTokens:needed+31}];
  const p=choose([content],{modelWindows:windows});
  assert.equal(p.summary.effectiveInputBudgetTokens,needed-1);
  assert.deepEqual(p.summary.selectedBlockIds,[]);
});
test('required overflow and impossible model windows fail closed without dispatch',async()=>{
  for(const context of [ctx([block('core','x'.repeat(4000),true)]),ctx([block('core','x',true)],{modelWindows:[{targetId:'a',contextTokens:20},{targetId:'b',contextTokens:1000}]})]){
    await assert.rejects(race(req(context),{env,fetcher:()=>assert.fail('dispatch')}),/required_context_exceeds_budget/);
  }
});
test('UTF-8 and escape overhead are counted on the actual JSON-framed prompt',()=>{
  const text='Türkçe 漢字 🙂\n"quoted" \\ slash';
  const p=choose([block('context',text,true)]);
  assert.equal(jsonPayload(p.prompt).context[0].text,text);
  assert.equal(p.summary.assumedInputTokens,Buffer.byteLength(p.prompt,'utf8')+128);
  assert.ok(p.summary.assumedInputTokens>p.prompt.length+128);
});
test('optional data restricted to one target is never sent to the full approved pool',async()=>{
  const restricted=block('restricted','Private local-only note',false,100,[],['b']);
  const shared=block('shared','Public fixture note',true);
  const q=req(ctx([restricted,shared]));
  let n=0;
  const r=await race(q,{env,fetcher:async(url,o)=>{
    n++;const data=JSON.stringify(JSON.parse(o.body));assert.ok(data.includes('Public fixture note'));assert.ok(!data.includes('Private local-only note'));
    return n===1?new Response('',{status:503}):local();
  }});
  assert.equal(n,2);assert.equal(r.provisionalTargetId,'b');assert.deepEqual(r.context.omittedBlocks,[{id:'restricted',reason:'target_audience'}]);
});
test('required audience mismatch refuses before any model call including via dependencies',async()=>{
  const privateBlock=block('secret-local','private fixture',false,1,[],['b']);
  for(const blocks of [[{...privateBlock,required:true}],[privateBlock,block('core','core',true,1,['secret-local'])]]){
    await assert.rejects(race(req(ctx(blocks)),{env,fetcher:()=>assert.fail('dispatch')}),/required_context_audience_mismatch/);
  }
});
test('optional inaccessible dependency prevents its parent from being sent',()=>{
  const p=choose([block('dep','hidden',false,1,[],[]),block('parent','dependent',false,100,['dep'])]);
  assert.deepEqual(p.summary.selectedBlockIds,[]);
  assert.deepEqual(p.summary.omittedBlocks,[{id:'dep',reason:'target_audience'},{id:'parent',reason:'dependency_audience'}]);
});
test('cycles and unknown dependencies are rejected even when optional or unapproved audience',()=>{
  for(const blocks of [[block('a','a',false,1,['b']),block('b','b',false,1,['a'],[])],[block('a','a',false,1,['missing'])],[block('a','a',false,1,['a'])]]){
    assert.throws(()=>choose(blocks),/invalid_context_budget|context_dependency_cycle/);
  }
});
test('credential-like known key never leaves even an omitted block or plan ID',async()=>{
  for(const b of [block('optional',env.OPENAI_API_KEY,false,1,[],[]),block('optional','"fixture-secret-not-\\u0072eal"',false,1,[],[])]){
    await assert.rejects(race(req(ctx([b])),{env,fetcher:()=>assert.fail('dispatch')}),/credential_in_input/);
  }
});
test('strict explicit context transfer approval, shapes, priorities, audience lists and capacity mapping',()=>{
  const b=block('a','x');
  for(const context of [ctx([b],{approveTransfer:false}),ctx([b],{approveTransfer:'true'}),ctx([b],{inputBudgetTokens:127}),ctx([b],{modelWindows:[{targetId:'a',contextTokens:1000}]}),ctx([b],{modelWindows:[{targetId:'a',contextTokens:1000},{targetId:'a',contextTokens:1000}]}),
    ctx([{...b,priority:101}]),ctx([{...b,required:1}]),ctx([{...b,allowedTargetIds:['other']}]),ctx([b,b]),ctx(new Array(1)),ctx(Array(25).fill(b)),ctx([b],{ignoreBudget:true})]){
    assert.throws(()=>plan(req(context),env),/invalid_context_budget|context_transfer_approval_required/);
  }
});
test('context accessors cannot manufacture approval or change block content',()=>{
  const c=ctx([block('a','x')]);let hits=0;
  Object.defineProperty(c.blocks[0],'text',{enumerable:true,get(){hits++;return 'y';}});
  assert.throws(()=>plan(req(c),env),/invalid_context_budget/);assert.equal(hits,0);
});
test('offline and runtime context report agree and planned cost uses actual packed input',async()=>{
  const q=req(ctx([block('required','private arbitrary fixture',true),block('optional','x'.repeat(3000),false,1)]));
  const p=plan(q,env);let body;
  assert.ok(!JSON.stringify(p).includes('private arbitrary fixture'));
  const r=await race(q,{env,fetcher:async(u,o)=>{body=JSON.parse(o.body).messages[0].content;return chat();}});
  assert.equal(p.context.assumedInputTokens,assumedPromptTokens(body));
  assert.equal(r.budget.assumedInputTokens,p.context.assumedInputTokens);
  assert.equal(p.plannedEstimatedUsd,(p.context.assumedInputTokens+2*32)/1e6);
  assert.deepEqual(p.context,r.context);assert.ok(!body.includes('x'.repeat(3000)));
});
test('retry and fallback reserve all approved calls with same packed estimate',()=>{
  const q=req(ctx([block('required','x',true)]),{retry:{maxAttempts:2},maxCloudCalls:2});
  const p=plan(q,env);
  assert.equal(p.plannedCloudCalls,2);assert.equal(p.limits.reservedOutputTokens,4*32);
  assert.equal(p.plannedEstimatedUsd,2*(p.context.assumedInputTokens+2*32)/1e6);
});
test('no context option preserves legacy raw prompt and original estimate',async()=>{
  const q=req(undefined),p=plan(q,env);
  assert.equal(Object.hasOwn(p,'context'),false);
  let sent;const r=await race(q,{env,fetcher:async(u,o)=>{sent=JSON.parse(o.body).messages[0].content;return chat();}});
  assert.equal(sent,q.prompt);assert.equal(r.budget.assumedInputTokens,assumedPromptTokens(q.prompt));
});
test('context packing never bypasses independent privacy, cloud consent or budget gates',async()=>{
  for(const extra of [{allowCloud:false},{privacy:{mode:'local_only'}},{maxCloudCalls:0},{maxTotalCalls:1},{estimatedBudgetUsd:0}]){
    await assert.rejects(race(req(ctx([block('core','x',true)]),extra),{env,fetcher:()=>assert.fail('dispatch')}));
  }
});
test('context-aware race cannot use an unaugmented automatic combined judge question',()=>{
  const q=req(ctx([block('core','x',true)]));
  assert.throws(()=>combinedPlan({raceRequest:q,judgeRequest:{},limits:{maxCalls:3,maxCloudCalls:2,maxOutputTokens:1000,estimatedBudgetUsd:1}},env),/combined_context_requires_separate_review/);
  assert.throws(()=>commercialTaskPlan({race:q,review:{approved:true}},env),/context_requires_separate_review/);
  assert.equal(commercialTaskPlan({race:q,review:{approved:false}},env).review,'denied');
});
test('workflow orders declared dependencies deterministically without execution or raw output',()=>{
  const input=wf([stage('end',staticReq('private end'),['start']),stage('side',staticReq('private side')),stage('start',staticReq('private start'))]);
  const p=workflowPlan(input,env,{now:fixedNow});
  assert.deepEqual(p.stages.map(s=>s.id),['side','start','end']);
  assert.equal(p.stages[2].handoff,'separate_approval_and_replan');assert.equal(p.execution,'not_run');
  assert.ok(!JSON.stringify(p).includes('private end')&&!JSON.stringify(p).includes('private start'));
  assert.equal(p.reservation.calls,3);assert.equal(p.reservation.cloudCalls,3);assert.equal(p.reservation.outputTokens,48);
});
test('workflow aggregate uses full reservations including filtered targets and retries',()=>{
  const q=req(undefined,{routing:{policy:'given-order',requirements:{tools:true}},retry:{maxAttempts:2},maxCloudCalls:2});
  q.targets=[targets[0],{id:'b',provider:'llamacpp',model:'fixture-local'}];
  const p=workflowPlan(wf([stage('one',q),stage('two',staticReq())]),env,{now:fixedNow});
  assert.equal(p.stages[0].planned.targets.length,1);
  assert.equal(p.reservation.calls,5);assert.equal(p.reservation.cloudCalls,3);assert.equal(p.reservation.outputTokens,144);
});
test('workflow budget summation rejects a cap that covers each stage separately but not together',()=>{
  const q=staticReq('42'),single=plan(q,env).plannedEstimatedUsd;
  const input=wf([stage('a',q),stage('b',q)],{estimatedBudgetUsd:single});
  assert.throws(()=>workflowPlan(input,env,{now:fixedNow}),/workflow_budget_exceeded/);
});
test('workflow enforces aggregate calls, tokens, cloud limits, and unpriced refusal',()=>{
  const stages=[stage('a',staticReq()),stage('b',staticReq())];
  for(const limits of [{maxCalls:1},{maxCloudCalls:1},{maxOutputTokens:31}])assert.throws(()=>workflowPlan(wf(stages,limits),env,{now:fixedNow}),/workflow_limit_exceeded/);
  assert.throws(()=>workflowPlan(wf([stage('a',staticReq('x',{rates:undefined}))]),env,{now:fixedNow}),/workflow_missing_estimate/);
});
test('workflow rejects cycles, unknown dependencies, duplicate IDs and extra controls',()=>{
  for(const stages of [[stage('a',staticReq(),['b']),stage('b',staticReq(),['a'])],[stage('a',staticReq(),['a'])],[stage('a',staticReq(),['missing'])],[stage('a',staticReq()),stage('a',staticReq())],[{...stage('a',staticReq()),run:true}]]){
    assert.throws(()=>workflowPlan(wf(stages),env,{now:fixedNow}),/invalid_workflow_plan|workflow_dependency_cycle/);
  }
});
test('workflow context cost and explicit model windows use same per-stage runtime plan',()=>{
  const q=req(ctx([block('core','x',true)]));
  const p=workflowPlan(wf([stage('first',q)]),env,{now:fixedNow});
  assert.deepEqual(p.stages[0].planned,plan(q,env,{now:fixedNow}));
  assert.equal(p.reservation.estimatedUsd,p.stages[0].planned.plannedEstimatedUsd);
});
test('workflow shares one host clock, rejects malformed stages and never turns getters into approvals',()=>{
  let n=0;const q=wf([stage('a',staticReq()),stage('b',staticReq())]);
  workflowPlan(q,env,{now:()=>{n++;return fixedNow();}});assert.equal(n,1);
  assert.throws(()=>workflowPlan(q,env,{now:()=>NaN}),/invalid_time/);
  let hits=0;Object.defineProperty(q.stages[0],'request',{enumerable:true,get(){hits++;return staticReq();}});
  assert.throws(()=>workflowPlan(q,env,{now:fixedNow}),/invalid_workflow_plan/);assert.equal(hits,0);
});
