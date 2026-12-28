import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtemp,rm,readFile,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {traceFromCliInput} from '../scripts/trace-export.mjs';
const cli=fileURLToPath(new URL('../scripts/trace-export.mjs',import.meta.url));
const report={status:'ok',mode:'parallel',results:[{provider:'ollama',targetId:'a',model:'alpha',status:'ok',latencyMs:5,text:'42',finish:'stop'}]};
const run=(input,args=[],env={})=>spawnSync(process.execPath,[cli,...args],{input:typeof input==='string'?input:JSON.stringify(input),encoding:'utf8',env:{PATH:process.env.PATH,SystemRoot:process.env.SystemRoot,...env}});

test('trace CLI requires explicit opt-in and rejects unknown options',()=>{
  let r=run({report});assert.equal(r.status,1);assert.equal(JSON.parse(r.stdout).error,'trace_export_opt_in_required');
  r=run({optIn:true,report,prompt:'x'});assert.equal(r.status,1);assert.equal(JSON.parse(r.stdout).error,'invalid_trace_options');
  r=run('{bad');assert.equal(JSON.parse(r.stdout).error,'invalid_json_input');
  r=run({optIn:true,report},['--overwrite','x']);assert.equal(JSON.parse(r.stdout).error,'invalid_cli_option');
  assert.throws(()=>traceFromCliInput([],{}),{code:'invalid_trace_options'});
});

test('trace CLI prints a digest-only trace and withholds text containing a configured key',()=>{
  let r=run({optIn:true,report});assert.equal(r.status,0);
  const t=JSON.parse(r.stdout);assert.equal(t.kind,'sumai_execution_trace');assert.ok(!r.stdout.includes('"42"'));assert.equal(t.results[0].response.characters,2);
  const secret='fixture-openai-key-not-real';
  r=run({optIn:true,includeText:true,report:{...report,results:[{...report.results[0],text:'42 '+secret}]}},[],{OPENAI_API_KEY:secret});
  assert.equal(r.status,0);assert.ok(!r.stdout.includes(secret));assert.equal(JSON.parse(r.stdout).results[0].response.withheld,'credential_detected');
});

test('trace CLI --save-new publishes a new file and never overwrites',async()=>{
  const dir=await mkdtemp(join(tmpdir(),'sumai-trace-cli-'));
  try{
    const path=join(dir,'trace.json');
    let r=run({optIn:true,report},['--save-new',path]);assert.equal(r.status,0,r.stdout);
    assert.equal(JSON.parse(await readFile(path,'utf8')).kind,'sumai_execution_trace');
    await writeFile(path,'keep');
    r=run({optIn:true,report},['--save-new',path]);assert.equal(r.status,1);assert.equal(await readFile(path,'utf8'),'keep');
  }finally{await rm(dir,{recursive:true,force:true});}
});
