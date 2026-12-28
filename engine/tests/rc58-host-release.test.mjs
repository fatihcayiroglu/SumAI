import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,readFile,rm,cp} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {installHost} from '../scripts/host-install.mjs';
const source=fileURLToPath(new URL('../',import.meta.url));
const hosts=[['claude-code','.claude'],['codex','.agents'],['cursor','.cursor']];
const hash=v=>createHash('sha256').update(v).digest('hex');
async function project(fn){const p=await mkdtemp(join(tmpdir(),'sumai release check '));try{await fn(p);}finally{await rm(p,{recursive:true,force:true});}}
function check(host,p,src=source){const r=spawnSync(process.execPath,[join(src,'scripts','host-layout.mjs'),'--check',host,p],{encoding:'utf8',timeout:15000});assert.ifError(r.error);return {status:r.status,body:JSON.parse(r.stdout)};}
for(const [host,dir] of hosts)test('layout CLI rejects a different self-consistent package: '+host,()=>project(async p=>{const root=join(p,dir,'skills','sumai-agent');await mkdir(root,{recursive:true});const skill='---\nname: sumai-agent\ndescription: Other release\n---\n';await writeFile(join(root,'SKILL.md'),skill);await writeFile(join(root,'MANIFEST.sha256'),hash(skill)+'  SKILL.md\n');const r=check(host,p);assert.equal(r.status,1);assert.equal(r.body.error,'host_layout_invalid');}));
test('matching source and installed full release passes',()=>project(async p=>{const installed=await installHost('codex',p,{execute:true});const r=check('codex',p);assert.equal(r.status,0);assert.equal(r.body.status,'layout_verified');assert.equal(r.body.integrity.manifestSha256,installed.integrity.manifestSha256);assert.equal(r.body.hostExecution,'not_run');}));
test('full installed release with recomputed manifest is rejected',()=>project(async p=>{await installHost('codex',p,{execute:true});const root=join(p,'.agents','skills','sumai-agent');const f=join(root,'SKILL.md'),m=join(root,'MANIFEST.sha256');const old=await readFile(f),next=Buffer.concat([old,Buffer.from('\nDifferent release\n')]);await writeFile(f,next);await writeFile(m,(await readFile(m,'utf8')).replace(hash(old),hash(next)));assert.equal(check('codex',p).status,1);}));
test('corrupted source cannot authorize installed layout',()=>project(async p=>{await installHost('codex',p,{execute:true});const src=await mkdtemp(join(tmpdir(),'sumai source check '));try{await cp(source,src,{recursive:true});await writeFile(join(src,'SKILL.md'),'corrupt');assert.equal(check('codex',p,src).status,1);}finally{await rm(src,{recursive:true,force:true});}}));
