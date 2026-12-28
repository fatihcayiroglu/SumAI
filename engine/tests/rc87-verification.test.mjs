// RC87: bounded JSON Schema checks and explicitly authorized, isolated test execution.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'node:net';
import {readdir} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {fileURLToPath} from 'node:url';
import {validateCheck,verify} from '../scripts/verify.mjs';
import {race} from '../scripts/race.mjs';
import {runIsolatedTests,isolationCapabilities} from '../scripts/isolated-test.mjs';
const schema={type:'object',required:['answer','confidence'],additionalProperties:false,properties:{answer:{type:'integer',minimum:0},confidence:{enum:['low','medium','high']},notes:{type:'array',maxItems:2,items:{type:'string',maxLength:5}}}};
test('json-schema checks validate structure without executing anything',()=>{
  const check=validateCheck({kind:'json-schema',schema});
  assert.equal(verify('{"answer":42,"confidence":"high"}',check).passed,true);
  const cases=[['{"answer":-1,"confidence":"high"}','$.answer','minimum'],['{"answer":4.5,"confidence":"high"}','$.answer','type'],['{"answer":1}','$.confidence','required'],['{"answer":1,"confidence":"high","x":1}','$.x','additionalProperties'],['{"answer":1,"confidence":"sure"}','$.confidence','enum'],['{"answer":1,"confidence":"low","notes":["a","b","c"]}','$.notes','maxItems'],['{"answer":1,"confidence":"low","notes":["toolong"]}','$.notes[0]','maxLength']];
  for(const [text,path,keyword] of cases){const r=verify(text,check);assert.equal(r.passed,false,text);assert.equal(r.reason,'schema_violation');assert.deepEqual(r.violation,{path,keyword},text);}
  assert.equal(verify('{"answer":1,"answer":2,"confidence":"low"}',check).reason,'duplicate_json_key');
  assert.equal(verify('not json',check).passed,false);
  assert.match(verify('{"answer":1,"confidence":"low"}',check).scope,/not factual correctness/);
});
test('unsafe or unbounded schema features are refused',()=>{
  for(const bad of [{type:'string',pattern:'^(a+)+$'},{$ref:'#/x'},{type:'object',properties:{a:{format:'email'}}},{type:'nope'},{enum:[]},{enum:[{}]},{minLength:-1},{additionalProperties:{}},{required:['a','a']}])
    assert.throws(()=>validateCheck({kind:'json-schema',schema:bad}),{code:'invalid_check'},JSON.stringify(bad));
  let deep={};for(let i=0;i<20;i++)deep={type:'array',items:deep};
  assert.throws(()=>validateCheck({kind:'json-schema',schema:deep}),{code:'invalid_check'});
  assert.throws(()=>validateCheck({kind:'json-schema',schema:{},extra:1}),{code:'invalid_check'});
});
test('a race can require schema-valid answers before selection',async()=>{
  const reply=t=>Response.json({message:{content:t},done:true,done_reason:'stop'});
  const r=await race({prompt:'Answer as JSON',targets:[{id:'a',provider:'ollama',model:'m1'},{id:'b',provider:'vllm',model:'m2'}],check:{kind:'json-schema',schema}},{env:{},fetcher:async url=>url.includes('11434')?reply('{"answer":42}'):Response.json({choices:[{message:{content:'{"answer":42,"confidence":"high"}'},finish_reason:'stop'}]})});
  assert.equal(r.provisionalTargetId,'b');assert.equal(r.results.find(x=>x.targetId==='a').verification.violation.keyword,'required');
});
const authorization=network=>({approved:true,scope:'run_candidate_code_in_isolated_child',...(network?{acceptUnrestrictedNetwork:true}:{})});
const caps=isolationCapabilities();
const needsNetworkAck=caps.network!=='denied';
test('isolated execution needs explicit authorization and refuses weaker isolation',async()=>{
  const base={source:'export const f=()=>1;',cases:[{name:'one',export:'f',args:[],expected:1}]};
  for(const a of [undefined,{approved:true},{approved:'yes',scope:'run_candidate_code_in_isolated_child'},{approved:true,scope:'shell'}])
    await assert.rejects(runIsolatedTests({...base,...(a?{authorization:a}:{})}),{code:'execution_authorization_required'});
  await assert.rejects(runIsolatedTests({...base,authorization:authorization(true)},{flags:new Set()}),{code:'isolation_unavailable'});
  await assert.rejects(runIsolatedTests({...base,authorization:authorization(false)},{flags:new Set(['--permission'])}),{code:'isolation_insufficient_network_unrestricted'});
  for(const bad of [{...base,cases:[{name:'x',export:'f; process.exit()',args:[],expected:1}]},{...base,cases:[{name:'x',export:'f',args:[],expected:1,command:'rm -rf /'}]},{...base,source:''}])
    await assert.rejects(runIsolatedTests({...bad,authorization:authorization(true)}),{code:'invalid_isolated_test'});
});
test('operator cases pass or fail against candidate code',async()=>{
  const r=await runIsolatedTests({source:'export const add=(a,b)=>a+b;export async function shape(){return {b:[1,{c:null}],a:"x"}}export const nope=()=>undefined;export const boom=()=>{throw new Error("x")};',
    cases:[{name:'add',export:'add',args:[2,3],expected:5},{name:'add wrong',export:'add',args:[2,2],expected:5},{name:'shape',export:'shape',args:[],expected:{a:'x',b:[1,{c:null}]}},{name:'undefined',export:'nope',args:[],expected:null},{name:'throws',export:'boom',args:[],expected:1},{name:'missing',export:'ghost',args:[],expected:1}],authorization:authorization(needsNetworkAck)});
  assert.equal(r.status,'failed');assert.equal(r.passed,2);
  assert.deepEqual(r.cases.map(c=>c.status+(c.error?':'+c.error:c.reason?':'+c.reason:'')),['passed','failed','passed','failed:result_not_json','error:threw','error:export_not_function']);
  assert.equal(r.command,'fixed_node_harness_no_shell');assert.equal(r.isolation.filesystemWrite,'denied');
});
const ALLOWED_CHILD_ENV=process.platform==='win32'?['HOMEDRIVE','HOMEPATH','LOGONSERVER','PATH','SYSTEMDRIVE','SYSTEMROOT','TEMP','USERDOMAIN','USERNAME','USERPROFILE','WINDIR']:process.platform==='darwin'?['__CF_USER_TEXT_ENCODING']:[];
test('candidate code cannot write files, start processes, read outside its directory or see the environment',async()=>{
  const source=`import {writeFileSync,readFileSync} from 'node:fs';import {spawnSync} from 'node:child_process';
export const write=()=>{writeFileSync(${JSON.stringify(tmpdir()+'/sumai-escape.txt')},'x');return 'written';};
export const run=()=>{spawnSync(process.execPath,['-v']);return 'ran';};
export const read=()=>{readFileSync(${JSON.stringify(fileURLToPath(import.meta.url))});return 'read';};
export const env=()=>process.env.SUMAI_ISOLATION_SENTINEL===undefined?Object.keys(process.env).map(k=>k.toUpperCase()).filter(k=>!${JSON.stringify(ALLOWED_CHILD_ENV)}.includes(k)).sort():'sentinel_visible';`;
  // The OS may add its own variables at process start (macOS adds __CF_USER_TEXT_ENCODING) and on Windows
  // libuv copies a fixed set of system variables; nothing else from the parent, including a planted sentinel,
  // may reach the candidate.
  process.env.SUMAI_ISOLATION_SENTINEL='parent-only';
  const r=await runIsolatedTests({source,cases:[{name:'write',export:'write',args:[],expected:'written'},{name:'run',export:'run',args:[],expected:'ran'},{name:'read',export:'read',args:[],expected:'read'},{name:'env',export:'env',args:[],expected:[]}],authorization:authorization(needsNetworkAck)});
  assert.deepEqual(r.cases.map(c=>c.status+(c.error?':'+c.error:'')),['error:permission_denied','error:permission_denied','error:permission_denied','passed']);
  assert.ok((await readdir(tmpdir())).every(n=>n!=='sumai-escape.txt'));
  delete process.env.SUMAI_ISOLATION_SENTINEL;
  assert.equal(r.tempCleanup.status,'removed');
  assert.equal(r.isolation.environment,process.platform==='win32'?'cleared_except_windows_system_variables':'cleared');
});
test('time limits kill runaway code and network isolation is reported as it really is',async()=>{
  const t=await runIsolatedTests({source:'export const spin=()=>{for(;;){}}',cases:[{name:'spin',export:'spin',args:[],expected:1}],authorization:authorization(needsNetworkAck),timeoutMs:300});
  assert.equal(t.status,'timeout');
  assert.equal(t.tempCleanup.status,'removed');
  const server=createServer(s=>s.end());await new Promise(r=>server.listen(0,'127.0.0.1',r));
  try{
    const port=server.address().port;
    const r=await runIsolatedTests({source:`import net from 'node:net';export const connect=()=>new Promise(res=>{try{const s=net.connect(${port},'127.0.0.1');s.on('connect',()=>{s.destroy();res('connected');});s.on('error',e=>res(e.code??'error'));}catch(e){res(e.code??'error');}});`,cases:[{name:'net',export:'connect',args:[],expected:'connected'}],authorization:authorization(needsNetworkAck)});
    if(r.isolation.network==='denied')assert.notEqual(r.cases[0].status,'passed');
    else assert.equal(r.isolation.network,'not_restricted');
  }finally{server.close();}
});
