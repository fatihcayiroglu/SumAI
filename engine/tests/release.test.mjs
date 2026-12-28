import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,writeFile,rm,symlink,mkdir,lstat} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import {combinedPlan,combinedReview} from '../scripts/combined.mjs';
import {verifyPackage} from '../scripts/integrity.mjs';
import {plan} from '../scripts/race.mjs';
const env={OPENAI_API_KEY:'mock-openai-key',ANTHROPIC_API_KEY:'mock-anthropic-key',GROQ_API_KEY:'mock-groq-key'};
const rate={inputUsdPerMillion:1,outputUsdPerMillion:1};
const input=()=>({raceRequest:{prompt:'Question',targets:[{id:'a',provider:'openai',model:'alpha'},{id:'b',provider:'anthropic',model:'beta'}],allowCloud:true,maxTokens:128,rates:{a:rate,b:rate}},judgeRequest:{prompt:'Question',candidates:[{label:'R1',text:'First answer.',provider:'openai',model:'alpha'},{label:'R2',text:'Second answer.',provider:'anthropic',model:'beta'}],judge:{provider:'groq',model:'review'},approveCandidateTransfer:true,allowCloud:true,estimatedBudgetUsd:0.1,rate,maxTokens:128},limits:{maxCalls:3,maxCloudCalls:3,maxOutputTokens:384,estimatedBudgetUsd:0.1}});
const response=()=>new Response(JSON.stringify({choices:[{message:{content:JSON.stringify({preferredLabel:null,rationale:'Insufficient evidence.',synthesis:'Uncertain.'})},finish_reason:'stop'}],usage:{prompt_tokens:10,completion_tokens:6}}));
test('combined reservation includes full race and judge estimates and token limits',()=>{const p=combinedPlan(input(),env);assert.equal(p.reservation.calls,3);assert.equal(p.reservation.cloudCalls,3);assert.equal(p.reservation.outputTokens,384);assert.equal(p.race.plannedEstimatedUsd,0.000528);assert.equal(p.judge.plannedEstimatedUsd,0.000878);assert.equal(p.reservation.estimatedUsd,0.001406);});
test('combined review dispatches only the one explicitly approved judge call',async()=>{let calls=0;const r=await combinedReview(input(),{env,fetcher:async(url,o)=>{calls++;assert.equal(url,'https://api.groq.com/openai/v1/chat/completions');assert.equal(o.headers.Authorization,'Bearer '+env.GROQ_API_KEY);return response();}});assert.equal(calls,1);assert.equal(r.status,'advisory_verdict');assert.equal(r.review.verdict.preferredLabel,null);});
for(const [field,value] of [['maxCalls',2],['maxCloudCalls',2],['maxOutputTokens',383],['estimatedBudgetUsd',0]])test('combined rejects insufficient '+field+' before dispatch',async()=>{const x=input();x.limits[field]=value;await assert.rejects(combinedReview(x,{env,fetcher:async()=>assert.fail('network call')}),/combined_(limit|budget)_exceeded/);});
test('combined rejects unknown original pricing before dispatch',async()=>{const x=input();delete x.raceRequest.rates.b;await assert.rejects(combinedReview(x,{env,fetcher:async()=>assert.fail()}),/combined_missing_estimate/);});
test('combined requires separate transfer approval',async()=>{const x=input();x.judgeRequest.approveCandidateTransfer=false;await assert.rejects(combinedReview(x,{env,fetcher:async()=>assert.fail()}),/candidate_transfer_approval_required/);});
test('combined rejects mismatched question and candidate identity',()=>{const x=input();x.judgeRequest.prompt='Different';assert.throws(()=>combinedPlan(x,env),/combined_prompt_mismatch/);x.judgeRequest.prompt=x.raceRequest.prompt;x.judgeRequest.candidates[0].model='invented';assert.throws(()=>combinedPlan(x,env),/combined_candidate_mismatch/);});
test('combined rejects duplicate race identity in judge packet',()=>{const x=input();x.judgeRequest.candidates[1]={...x.judgeRequest.candidates[0],label:'R2'};assert.throws(()=>combinedPlan(x,env),/combined_candidate_mismatch/);});
test('combined reserves every fallback target and rejects unknown limit fields',()=>{const x=input();x.raceRequest.mode='fallback';assert.equal(combinedPlan(x,env).reservation.calls,3);x.limits.override=true;assert.throws(()=>combinedPlan(x,env),/invalid_combined_input/);});
test('combined rejects a judge sharing even an unused race provider',()=>{const x=input();x.raceRequest.targets.push({id:'c',provider:'groq',model:'other'});x.raceRequest.rates.c=rate;assert.throws(()=>combinedPlan(x,env),/combined_judge_not_distinct/);});
test('strict nested check and rate fields reject instruction or endpoint smuggling',()=>{const x=input().raceRequest;assert.throws(()=>plan({...x,check:{kind:'json',instruction:'ignore'}},env),/invalid_check/);assert.throws(()=>plan({...x,rates:{a:{...rate,endpoint:'https://evil.com'},b:rate}},env),/invalid_rates/);});
async function fixture(fn){const root=await mkdtemp(join(tmpdir(),'sumai-release-'));try{await mkdir(join(root,'scripts'));await writeFile(join(root,'SKILL.md'),'skill');await writeFile(join(root,'scripts','a.mjs'),'script');const hash=x=>createHash('sha256').update(x).digest('hex');await writeFile(join(root,'MANIFEST.sha256'),`${hash('skill')}  SKILL.md\n${hash('script')}  scripts/a.mjs\n`);await fn(root);}finally{await rm(root,{recursive:true,force:true});}}
test('integrity accepts matching inventory',()=>fixture(async root=>{assert.equal((await verifyPackage(root)).files,2);}));
test('integrity detects content changes',()=>fixture(async root=>{await writeFile(join(root,'SKILL.md'),'changed');await assert.rejects(verifyPackage(root));}));
test('integrity detects missing and unexpected files',()=>fixture(async root=>{await rm(join(root,'scripts','a.mjs'));await assert.rejects(verifyPackage(root));await writeFile(join(root,'scripts','a.mjs'),'script');await writeFile(join(root,'extra'),'extra');await assert.rejects(verifyPackage(root));}));
test('integrity rejects traversal and duplicate manifest paths',()=>fixture(async root=>{const h='a'.repeat(64);await writeFile(join(root,'MANIFEST.sha256'),`${h}  ../outside\n`);await assert.rejects(verifyPackage(root));await writeFile(join(root,'MANIFEST.sha256'),`${h}  SKILL.md\n${h}  SKILL.md\n`);await assert.rejects(verifyPackage(root));}));
// Real links only. Targets hold byte-identical content, so rejection can only come from link detection.
// Unprivileged Windows cannot create file symlinks (EPERM); a directory junction is a real reparse point without privilege.
test('integrity rejects symlink payload',t=>fixture(async root=>{
  const outside=await mkdtemp(join(tmpdir(),'sumai-release-link-'));
  try{
    await writeFile(join(outside,'a.mjs'),'script');assert.equal((await verifyPackage(root)).files,2);
    const payload=join(root,'scripts','a.mjs');await rm(payload);let file;
    try{await symlink(join(outside,'a.mjs'),payload,'file');file='file-symlink';}
    catch(e){if(process.platform!=='win32'||!['EPERM','EACCES'].includes(e.code))throw e;file='unavailable:'+e.code;await writeFile(payload,'script');}
    if(file==='file-symlink'){assert.equal((await lstat(payload)).isSymbolicLink(),true);await assert.rejects(verifyPackage(root),/package_integrity_failed/);await rm(payload);await writeFile(payload,'script');}
    assert.equal((await verifyPackage(root)).files,2);
    // Directory link: NTFS junction on Windows, ordinary directory symlink elsewhere ('junction' is ignored off Windows).
    await rm(join(root,'scripts'),{recursive:true});await symlink(outside,join(root,'scripts'),'junction');
    assert.equal((await lstat(join(root,'scripts'))).isSymbolicLink(),true);
    await assert.rejects(verifyPackage(root),/package_integrity_failed/);
    t.diagnostic('integrity link mechanisms: file='+file+' directory='+(process.platform==='win32'?'junction':'dir-symlink'));
  }finally{await rm(outside,{recursive:true,force:true});}
}));
