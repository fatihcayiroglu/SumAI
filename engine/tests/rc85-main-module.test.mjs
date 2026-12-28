import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,symlink,rm} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {spawnSync} from 'node:child_process';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {isMainModule} from '../scripts/main-module.mjs';
const root=fileURLToPath(new URL('../',import.meta.url));
const self=fileURLToPath(new URL('../scripts/main-module.mjs',import.meta.url));
async function linkedRoot(t){
  const dir=await mkdtemp(join(tmpdir(),'sumai-main-link-'));t.after(()=>rm(dir,{recursive:true,force:true}));
  const link=join(dir,'linked package');
  try{await symlink(root,link,'dir');t.diagnostic('mechanism: directory symlink');}
  catch(error){if(process.platform!=='win32'||error?.code!=='EPERM')throw error;await symlink(root,link,'junction');t.diagnostic('mechanism: junction');}
  return link;
}
test('isMainModule matches direct and canonical paths only',async t=>{
  const url=pathToFileURL(self).href;
  assert.equal(isMainModule(url,self),true);
  assert.equal(isMainModule(url,undefined),false);
  assert.equal(isMainModule(url,''),false);
  assert.equal(isMainModule(url,join(root,'scripts','missing-entry.mjs')),false);
  assert.equal(isMainModule(url,join(root,'scripts','race.mjs')),false);
  const link=await linkedRoot(t);
  assert.equal(isMainModule(url,join(link,'scripts','main-module.mjs')),true);
});
test('CLI entry reached through a linked directory still runs and prints its result',async t=>{
  const link=await linkedRoot(t);
  const r=spawnSync(process.execPath,[join(link,'scripts','quickstart.mjs'),'--local','sumai-offline-fixture'],{cwd:link,encoding:'utf8',timeout:15000,windowsHide:true});
  assert.equal(r.status,0,r.stderr);
  assert.notEqual(r.stdout.trim(),'','entry point was skipped and exited silently');
  const out=JSON.parse(r.stdout);
  assert.equal(out.allowCloud,false);
  assert.equal(out.targets[0].model,'sumai-offline-fixture');
});
