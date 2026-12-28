import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,rm,readdir} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {saveNew,updateHistory} from '../scripts/history.mjs';
const env={};
const state={schemaVersion:1,runs:[]};
const targets=[{provider:'ollama',model:'test'}];
async function inTemp(fn){const dir=await mkdtemp(join(tmpdir(),'sumai-history-'));try{await fn(dir);}finally{await rm(dir,{recursive:true,force:true});}}
for(const filename of ['NUL.json','con.extra.json','COM1.json','LPT9.json','COM¹.json','base.txt:stream.json','bad?.json','bad\nname.json','bad .json:extra.json']){
  test(`history rejects unsafe portable file name ${JSON.stringify(filename)}`,()=>inTemp(async dir=>{
    await assert.rejects(saveNew(join(dir,filename),state,env),/invalid_history/);
    assert.deepEqual(await readdir(dir),[]);
  }));
}
test('history refuses sparse prior runs before writing',()=>inTemp(async dir=>{
  await assert.rejects(saveNew(join(dir,'state.json'),{schemaVersion:1,runs:Array(2)},env),/invalid_history/);
  assert.deepEqual(await readdir(dir),[]);
}));
test('history refuses sparse prior runs during update',()=>assert.throws(()=>updateHistory({previous:{schemaVersion:1,runs:Array(2)},targets},env),/invalid_history/));
test('history permits ordinary Unicode and spaces in destination name',()=>inTemp(async dir=>{
  const path=join(dir,'Türkçe geçmiş 01.json');await saveNew(path,state,env);assert.deepEqual(JSON.parse(await readFile(path,'utf8')),state);
}));
test('history permits device-like names that are not reserved',()=>inTemp(async dir=>{
  const path=join(dir,'COM10.json');await saveNew(path,state,env);assert.deepEqual(JSON.parse(await readFile(path,'utf8')),state);
}));
import {validateSnapshotPath} from '../scripts/history.mjs';
test('Windows path grammar rejects UNC, device namespaces, drive-relative paths and stream parents',()=>{
  for(const path of ['\\\\server\\share\\state.json','\\\\?\\C:\\state.json','C:state.json','C:\\dir:stream\\state.json','C:\\NUL\\state.json','C:\\COM².txt\\state.json','C:\\name.\\state.json'])assert.throws(()=>validateSnapshotPath(path,'win32'),/invalid_history/);
});
test('Windows path grammar permits ordinary drive and relative paths',()=>{
  for(const path of ['C:\\Türkçe geçmiş\\state.json','C:/folder/state.json','../folder/state.json','.\\state.json'])assert.doesNotThrow(()=>validateSnapshotPath(path,'win32'));
});
test('snapshot writer rejects missing state without creating a file',()=>inTemp(async dir=>{
  await assert.rejects(saveNew(join(dir,'state.json'),undefined,env),/invalid_history/);
  assert.deepEqual(await readdir(dir),[]);
}));
