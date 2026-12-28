// RC87: opt-in execution trace export built from an allowlist, with prompt omission,
// response digests, credential screening and exclusive file publication.
import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import {race} from '../scripts/race.mjs';
import {buildTrace,writeTrace} from '../scripts/trace-export.mjs';
const env={OPENAI_API_KEY:'fixture-openai-secret-value',GROQ_API_KEY:'fixture-groq-secret-value'};
const targets=[{id:'a',provider:'openai',model:'fixture-a'},{id:'b',provider:'groq',model:'fixture-b'}];
const PROMPT='PRIVATE PROMPT do-not-export 7781';
const chat=text=>()=>Response.json({choices:[{message:{content:text},finish_reason:'stop'}],usage:{prompt_tokens:12,completion_tokens:3,prompt_tokens_details:{cached_tokens:4}}});
const run=async(text='answer 42')=>race({prompt:PROMPT,targets,allowCloud:true,maxTokens:10},{env,fetcher:chat(text)});
const sha=s=>createHash('sha256').update(s,'utf8').digest('hex');

test('trace export requires an explicit opt-in and rejects malformed options',async()=>{
  const report=await run();
  for(const opts of [undefined,{},{optIn:'true'},{optIn:1}])assert.throws(()=>buildTrace(report,opts),{code:'trace_export_opt_in_required'});
  assert.throws(()=>buildTrace(report,{optIn:true,includeText:'yes'}),{code:'invalid_trace_options'});
  assert.throws(()=>buildTrace({results:'x'},{optIn:true}),{code:'invalid_trace_report'});
  assert.throws(()=>buildTrace(null,{optIn:true}),{code:'invalid_trace_report'});
});
test('the default trace omits the prompt and replaces response text with a digest',async()=>{
  const report=await run('answer 42');
  const t=buildTrace(report,{optIn:true,env});
  const json=JSON.stringify(t);
  assert.ok(!json.includes(PROMPT)&&!json.includes('answer 42'));
  assert.equal(t.kind,'sumai_execution_trace');assert.equal(t.redaction.prompt,'omitted');assert.equal(t.redaction.responseText,'digest_only');
  assert.deepEqual(t.results.map(r=>r.targetId),['a','b']);
  assert.deepEqual(t.results[0].response,{sha256:sha('answer 42'),characters:9});
  assert.equal(t.results[0].status,'ok');assert.equal(t.results[0].usage.inputTokens,12);
  assert.deepEqual(t.results[0].usage.categories,{uncachedInput:8,cachedInput:4,cacheWrite:0,output:3});
  assert.match(t.disclaimer,/not invoices/);
});
test('unknown report fields are never copied, even when they hold secrets',async()=>{
  const report=await run();
  const tampered={...report,secretField:env.OPENAI_API_KEY,results:report.results.map(r=>({...r,headers:{authorization:'Bearer '+env.OPENAI_API_KEY},rawBody:PROMPT}))};
  const json=JSON.stringify(buildTrace(tampered,{optIn:true,env}));
  assert.ok(!json.includes('secretField')&&!json.includes('headers')&&!json.includes(env.OPENAI_API_KEY)&&!json.includes(PROMPT));
});
test('opted-in response text is withheld when it carries a configured credential',async()=>{
  const report=await run('clean text');
  const t=buildTrace(report,{optIn:true,includeText:true,env});
  assert.equal(t.results[0].response.text,'clean text');assert.equal(t.redaction.textWithheld,0);
  const leaked={...report,results:report.results.map(r=>({...r,text:'key is '+env.GROQ_API_KEY}))};
  const u=buildTrace(leaked,{optIn:true,includeText:true,env});
  assert.ok(!JSON.stringify(u).includes(env.GROQ_API_KEY));
  assert.equal(u.results[0].response.text,null);assert.equal(u.results[0].response.withheld,'credential_detected');assert.equal(u.redaction.textWithheld,2);
  const badModel={...report,results:report.results.map(r=>({...r,model:env.OPENAI_API_KEY}))};
  assert.ok(!JSON.stringify(buildTrace(badModel,{optIn:true,env})).includes(env.OPENAI_API_KEY));
});
test('model identifiers can be hashed and non-identifier strings are dropped',async()=>{
  const report=await run();
  const t=buildTrace(report,{optIn:true,hashModels:true,env});
  assert.match(t.results[0].model,/^sha256:[0-9a-f]{16}$/);assert.equal(t.redaction.models,'hashed');
  const odd={...report,results:report.results.map(r=>({...r,status:'ok\nINJECTED',finish:'<script>'}))};
  const u=buildTrace(odd,{optIn:true,env});
  assert.equal(u.results[0].status,null);assert.equal(u.results[0].finish,null);
});
test('a trace file is published exclusively and never overwrites an existing file',async()=>{
  const dir=await mkdtemp(join(tmpdir(),'sumai-trace-'));
  try{
    const t=buildTrace(await run(),{optIn:true,env});
    const path=join(dir,'trace.json');
    const out=await writeTrace(path,t);
    assert.equal(out.exclusivity,'guaranteed');
    assert.deepEqual(JSON.parse(await readFile(path,'utf8')).results.length,2);
    await writeFile(join(dir,'other.json'),'keep');
    await assert.rejects(writeTrace(join(dir,'other.json'),t),e=>e.code==='EEXIST'||e.code==='destination_exists'||/exist/i.test(e.code??e.message));
    assert.equal(await readFile(join(dir,'other.json'),'utf8'),'keep');
    await assert.rejects(writeTrace(join(dir,'trace.txt'),t));
    await assert.rejects(writeTrace(join(dir,'x.json'),{kind:'other'}),{code:'invalid_trace'});
  }finally{await rm(dir,{recursive:true,force:true});}
});
