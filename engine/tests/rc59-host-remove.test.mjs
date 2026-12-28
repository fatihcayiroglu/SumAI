import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,readFile,rm,lstat,symlink} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import {installHost} from '../scripts/host-install.mjs';
import {removeHost} from '../scripts/host-remove.mjs';
import {verifyPackage} from '../scripts/integrity.mjs';
const source=fileURLToPath(new URL('../',import.meta.url));
async function project(fn){const p=await mkdtemp(join(tmpdir(),'sumai remove '));try{await fn(p);}finally{await rm(p,{recursive:true,force:true});}}
const target=p=>join(p,'.agents','skills','sumai-agent');
for(const [host,dir] of [['codex','.agents'],['claude-code','.claude'],['cursor','.cursor']])test('remove exact installation only: '+host,()=>project(async p=>{
  const parent=join(p,dir,'skills'),sibling=join(parent,'other-skill');await mkdir(sibling,{recursive:true});await writeFile(join(sibling,'SKILL.md'),'keep');
  await installHost(host,p,{execute:true});const r=await removeHost(host,p,{execute:true});assert.equal(r.status,'removed_exact_release');assert.equal(r.hostExecution,'not_run');assert.equal(r.network,'not_used');
  await assert.rejects(lstat(join(parent,'sumai-agent')),{code:'ENOENT'});assert.equal(await readFile(join(sibling,'SKILL.md'),'utf8'),'keep');await verifyPackage(source);
}));
test('plan never removes installed files',()=>project(async p=>{await installHost('codex',p,{execute:true});assert.equal((await removeHost('codex',p)).status,'planned_not_removed');await verifyPackage(target(p));}));
test('modified skill is retained',()=>project(async p=>{await installHost('codex',p,{execute:true});const f=join(target(p),'SKILL.md');await writeFile(f,'user edit');await assert.rejects(removeHost('codex',p,{execute:true}));assert.equal(await readFile(f,'utf8'),'user edit');}));
test('extra user file is retained',()=>project(async p=>{await installHost('codex',p,{execute:true});const f=join(target(p),'notes.txt');await writeFile(f,'keep');await assert.rejects(removeHost('codex',p,{execute:true}));assert.equal(await readFile(f,'utf8'),'keep');}));
test('extra empty directory is retained',()=>project(async p=>{await installHost('codex',p,{execute:true});const d=join(target(p),'notes');await mkdir(d);await assert.rejects(removeHost('codex',p,{execute:true}));assert.ok((await lstat(d)).isDirectory());}));
test('cannot remove the verification source itself',()=>project(async p=>{await installHost('codex',p,{execute:true});await assert.rejects(removeHost('codex',p,{execute:true,source:target(p)}));await verifyPackage(target(p));}));
test('linked skill path is retained without removing its target',()=>project(async p=>{const d=join(p,'elsewhere');await mkdir(d);await writeFile(join(d,'keep'),'yes');await mkdir(join(p,'.agents','skills'),{recursive:true});await symlink(d,target(p),process.platform==='win32'?'junction':'dir');await assert.rejects(removeHost('codex',p,{execute:true}));assert.equal(await readFile(join(d,'keep'),'utf8'),'yes');assert.ok((await lstat(target(p))).isSymbolicLink());}));
test('CLI requires exact explicit execution flag',()=>project(async p=>{await installHost('codex',p,{execute:true});const r=spawnSync(process.execPath,[join(source,'scripts','host-remove.mjs'),'codex',p,'--force'],{encoding:'utf8',timeout:15000});assert.ifError(r.error);assert.equal(r.status,1);assert.equal(JSON.parse(r.stdout).error,'host_remove_failed');await verifyPackage(target(p));}));
