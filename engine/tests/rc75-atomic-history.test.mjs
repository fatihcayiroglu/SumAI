import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,readdir,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {saveNew} from '../scripts/history.mjs';
const state={schemaVersion:1,runs:[]};
test('concurrent snapshot writers publish exactly one complete file',async()=>{
 const dir=await mkdtemp(join(tmpdir(),'sumai-atomic-'));
 try{const path=join(dir,'state.json');const results=await Promise.allSettled(Array.from({length:16},()=>saveNew(path,state,{})));assert.equal(results.filter(r=>r.status==='fulfilled').length,1);assert.ok(results.filter(r=>r.status==='rejected').every(r=>r.reason.code==='EEXIST'));assert.deepEqual(JSON.parse(await readFile(path,'utf8')),state);assert.deepEqual(await readdir(dir),['state.json']);}finally{await rm(dir,{recursive:true,force:true});}
});
test('failed publication leaves no temporary files or changes to existing snapshot',async()=>{
 const dir=await mkdtemp(join(tmpdir(),'sumai-atomic-'));
 try{const path=join(dir,'state.json');await saveNew(path,state,{});const before=await readFile(path);await assert.rejects(saveNew(path,state,{}),{code:'EEXIST'});assert.deepEqual(await readFile(path),before);assert.deepEqual(await readdir(dir),['state.json']);}finally{await rm(dir,{recursive:true,force:true});}
});
