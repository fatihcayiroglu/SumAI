import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,mkdirSync,copyFileSync,writeFileSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
const runner=fileURLToPath(new URL('../scripts/test-all.mjs',import.meta.url));
function runFixture(body){
  const root=mkdtempSync(join(tmpdir(),'sumai-runner-env-'));
  try{
    mkdirSync(join(root,'scripts'));mkdirSync(join(root,'tests'));
    const script=join(root,'scripts','test-all.mjs');copyFileSync(runner,script);
    writeFileSync(join(root,'tests','fixture.test.mjs'),`import test from 'node:test';import assert from 'node:assert/strict';test('fixture',()=>{${body}});`);
    const env={...process.env,OPENAI_API_KEY:'fixture-not-real',SUMAI_CUSTOM_API_KEY:'fixture-not-real',UNRELATED_SECRET:'fixture-not-real',NODE_OPTIONS:'--trace-warnings',HTTP_PROXY:'http://127.0.0.1:9',HTTPS_PROXY:'http://127.0.0.1:9'};
    delete env.NODE_TEST_CONTEXT;
    // Set a deterministic PATH value only if none was supplied; the child uses an absolute Node path.
    if(!env.PATH&&!env.Path)env.PATH=tmpdir();
    return spawnSync(process.execPath,[script],{cwd:root,env,encoding:'utf8',timeout:15000});
  }finally{rmSync(root,{recursive:true,force:true});}
}
function passes(body){const r=runFixture(body);assert.equal(r.status,0,r.stdout+'\n'+r.stderr);assert.match(r.stdout,/^# pass 1\r?$/m);}
test('direct runner excludes provider credentials',()=>passes("assert.equal(process.env.OPENAI_API_KEY,undefined);assert.equal(process.env.SUMAI_CUSTOM_API_KEY,undefined);"));
test('direct runner excludes unrelated secrets',()=>passes("assert.equal(process.env.UNRELATED_SECRET,undefined);"));
test('direct runner excludes inherited Node options from test children',()=>passes("assert.equal(process.env.NODE_OPTIONS,undefined);"));
test('direct runner excludes proxy settings from test children',()=>passes("assert.equal(process.env.HTTP_PROXY,undefined);assert.equal(process.env.HTTPS_PROXY,undefined);"));
test('direct runner retains allowed PATH and propagates failure',()=>{passes("assert.ok(process.env.PATH||process.env.Path);");const r=runFixture("assert.fail('intentional fixture failure');");assert.equal(r.status,1);assert.match(r.stdout,/^# fail 1\r?$/m);});
