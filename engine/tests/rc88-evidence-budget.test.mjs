// RC88 CI finding: on a GitHub Windows runner the full suite inside preflight passed its tests but
// ran past the 120 s budget, and evidence-run only printed a bare evidence_run_failed. These tests
// pin the larger budgets against the CI job limit and the stage/reason reporting.
import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtemp,rm} from 'node:fs/promises';
import {readFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {testSummary,REGRESSION_TIMEOUT_MS,PREFLIGHT_REASONS} from '../scripts/preflight.mjs';
import {readChildReport,childReason,failureReport,PREFLIGHT_TIMEOUT_MS,MEMORY_GATE_TIMEOUT_MS} from '../scripts/evidence-run.mjs';
const script=name=>fileURLToPath(new URL(`../scripts/${name}`,import.meta.url));
const env={PATH:process.env.PATH,Path:process.env.Path,SystemRoot:process.env.SystemRoot,TEMP:process.env.TEMP,TMP:process.env.TMP};
const cli=(name,args)=>spawnSync(process.execPath,[script(name),...args],{encoding:'utf8',env,windowsHide:true});
const timedOut={status:null,signal:'SIGTERM',stdout:'',error:Object.assign(new Error('spawnSync ETIMEDOUT'),{code:'ETIMEDOUT'})};

test('a suite that runs out of time is reported as regression_timeout, not as a failed test',()=>{
  assert.throws(()=>testSummary(timedOut),{message:'regression_timeout'});
  assert.throws(()=>testSummary({status:1,stdout:''}),{message:'regression_failed'});
  assert.ok(PREFLIGHT_REASONS.has('regression_timeout'));
});

test('child budgets leave room for the slowest observed suite and fit the CI job limit',()=>{
  // Slowest suite seen on CI so far: 120 s (Windows). Keep at least twice that.
  assert.ok(REGRESSION_TIMEOUT_MS>=240000);
  assert.ok(PREFLIGHT_TIMEOUT_MS>REGRESSION_TIMEOUT_MS,'preflight must outlast the suite it runs');
  const minutes=Number(/timeout-minutes:\s*(\d+)/.exec(readFileSync(fileURLToPath(new URL('../references/ci-final-template.yml',import.meta.url)),'utf8'))[1]);
  // The job also runs the full suite once on its own and sets up Node; keep 3 minutes for that.
  assert.ok(PREFLIGHT_TIMEOUT_MS+MEMORY_GATE_TIMEOUT_MS<=minutes*60000-180000,`budgets exceed the ${minutes} minute job`);
});

test('a timed-out child report is marked as a timeout',()=>{
  assert.throws(()=>readChildReport(timedOut),e=>e.message==='evidence_run_failed'&&e.timedOut===true);
  assert.throws(()=>readChildReport({status:1,stdout:'{}'}),e=>e.message==='evidence_run_failed'&&e.timedOut===undefined);
});

test('only fixed preflight codes are carried from a failed child',()=>{
  assert.equal(childReason({stdout:'{"status":"error","error":"offline_preflight_failed","reason":"regression_timeout"}\n'}),'regression_timeout');
  assert.equal(childReason({stdout:'{"status":"error","reason":"rm -rf /"}'}),undefined);
  assert.equal(childReason({stdout:'not json'}),undefined);
  assert.equal(childReason({stdout:'{"reason":"regression_failed","x":1}{'}),undefined);
  assert.equal(childReason(undefined),undefined);
});

test('the failure report names only known stages and codes',()=>{
  assert.deepEqual(failureReport(Object.assign(new Error('evidence_run_failed'),{stage:'preflight',timedOut:true,reason:'regression_timeout'})),{status:'error',error:'evidence_run_failed',stage:'preflight',timedOut:true,reason:'regression_timeout'});
  assert.deepEqual(failureReport(Object.assign(new Error('x'),{stage:'C:\\secret',timedOut:'yes',reason:'free text'})),{status:'error',error:'evidence_run_failed'});
  assert.deepEqual(failureReport(undefined),{status:'error',error:'evidence_run_failed'});
});

test('the CLIs say where they stopped',async()=>{
  let r=cli('evidence-run.mjs',[]);
  assert.equal(r.status,1);assert.deepEqual(JSON.parse(r.stdout),{status:'error',error:'evidence_run_failed',stage:'arguments'});
  const dir=await mkdtemp(join(tmpdir(),'sumai-evidence-'));
  try{
    r=cli('evidence-run.mjs',[join(dir,'not-a-matrix-name')]);
    assert.equal(r.status,1);assert.deepEqual(JSON.parse(r.stdout),{status:'error',error:'evidence_run_failed',stage:'output'});
  }finally{await rm(dir,{recursive:true,force:true});}
  r=cli('preflight.mjs',['extra']);
  assert.equal(r.status,1);assert.deepEqual(JSON.parse(r.stdout),{status:'error',error:'offline_preflight_failed',reason:'invalid_option'});
});
