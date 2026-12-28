import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,mkdirSync,copyFileSync,writeFileSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
test('portable test runner emits TAP summaries regardless of runtime default reporter',()=>{
  const root=mkdtempSync(join(tmpdir(),'sumai-reporter-'));
  try{
    mkdirSync(join(root,'scripts'));mkdirSync(join(root,'tests'));
    const runner=join(root,'scripts','test-all.mjs');
    copyFileSync(fileURLToPath(new URL('../scripts/test-all.mjs',import.meta.url)),runner);
    writeFileSync(join(root,'tests','fixture.test.mjs'),"import {test} from 'node:test'; test('fixture',()=>{});\n");
    const env={...process.env,NODE_OPTIONS:''};delete env.NODE_TEST_CONTEXT;
    const r=spawnSync(process.execPath,[runner],{encoding:'utf8',timeout:10000,env});
    assert.equal(r.status,0,r.stderr);assert.match(r.stdout,/^TAP version 13\r?$/m);assert.match(r.stdout,/^# tests 1\r?$/m);assert.match(r.stdout,/^# pass 1\r?$/m);
  }finally{rmSync(root,{recursive:true,force:true});}
});
