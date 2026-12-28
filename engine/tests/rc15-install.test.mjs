import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,readFile,rm,lstat,readdir} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {createHash} from 'node:crypto';
import {verifyPackage} from '../scripts/integrity.mjs';
import {installHost} from '../scripts/host-install.mjs';
const skill='---\nname: sumai-agent\ndescription: Fixture\n---\n';
async function fixture(fn){const d=await mkdtemp(join(tmpdir(),'sumai-install-'));try{const source=join(d,'source'),project=join(d,'project');await mkdir(source);await mkdir(project);await mkdir(join(source,'scripts'));await writeFile(join(source,'SKILL.md'),skill);await writeFile(join(source,'scripts','a.mjs'),'fixture');await writeFile(join(source,'MANIFEST.sha256'),[['SKILL.md',skill],['scripts/a.mjs','fixture']].map(([p,v])=>createHash('sha256').update(v).digest('hex')+'  '+p+'\n').join(''));await fn(source,project);}finally{await rm(d,{recursive:true,force:true});}}
test('reject unlisted empty folder',()=>fixture(async source=>{await mkdir(join(source,'empty'));await assert.rejects(verifyPackage(source));}));
test('reject nested empty folder',()=>fixture(async source=>{await mkdir(join(source,'scripts','empty'));await assert.rejects(verifyPackage(source));}));
test('reject excessive directory inventory',()=>fixture(async source=>{for(let i=0;i<401;i++)await mkdir(join(source,'extra'+i));await assert.rejects(verifyPackage(source));}));
test('dry run leaves project unchanged',()=>fixture(async(source,project)=>{const r=await installHost('codex',project,{source});assert.equal(r.status,'planned_not_installed');assert.deepEqual(await readdir(project),[]);}));
for(const [host,dir] of [['claude-code','.claude'],['codex','.agents'],['cursor','.cursor']]){
 test('install verified fixture '+host,()=>fixture(async(source,project)=>{const r=await installHost(host,project,{source,execute:true});assert.equal(r.status,'installed_layout_verified');assert.equal(r.hostExecution,'not_run');const dest=join(project,dir,'skills','sumai-agent');assert.equal(await readFile(join(dest,'SKILL.md'),'utf8'),skill);assert.equal((await verifyPackage(dest)).files,2);await assert.rejects(installHost(host,project,{source,execute:true}));assert.equal(await readFile(join(dest,'SKILL.md'),'utf8'),skill);}));
 test('refuse existing skill '+host,()=>fixture(async(source,project)=>{const dest=join(project,dir,'skills','sumai-agent');await mkdir(dest,{recursive:true});await writeFile(join(dest,'sentinel'),'keep');await assert.rejects(installHost(host,project,{source,execute:true}));assert.equal(await readFile(join(dest,'sentinel'),'utf8'),'keep');}));
}
test('refuse corrupt source before creating layout',()=>fixture(async(source,project)=>{await writeFile(join(source,'SKILL.md'),'corrupt');await assert.rejects(installHost('codex',project,{source,execute:true}));assert.deepEqual(await readdir(project),[]);}));
test('reject source inside destination',()=>fixture(async(source,project)=>{const nested=join(project,'.agents','skills','sumai-agent','source');await mkdir(nested,{recursive:true});await assert.rejects(installHost('codex',project,{source:nested,execute:true}));}));
test('reject destination inside source',()=>fixture(async(source)=>{await assert.rejects(installHost('codex',source,{source,execute:true}));}));
test('reject relative destination',()=>fixture(async(source)=>{await assert.rejects(installHost('codex','relative',{source,execute:true}));}));
test('reject parent file without modifying it',()=>fixture(async(source,project)=>{await writeFile(join(project,'.agents'),'keep');await assert.rejects(installHost('codex',project,{source,execute:true}));assert.equal(await readFile(join(project,'.agents'),'utf8'),'keep');}));
test('reject invalid skill frontmatter and remove created skill',()=>fixture(async(source,project)=>{const bad='bad';await writeFile(join(source,'SKILL.md'),bad);const old=await readFile(join(source,'MANIFEST.sha256'),'utf8');await writeFile(join(source,'MANIFEST.sha256'),old.replace(createHash('sha256').update(skill).digest('hex'),createHash('sha256').update(bad).digest('hex')));await assert.rejects(installHost('codex',project,{source,execute:true}));await assert.rejects(lstat(join(project,'.agents','skills','sumai-agent'))); }));
for(const host of ['claude-code','codex','cursor'])test('install full packaged skill '+host,()=>fixture(async(_,project)=>{const r=await installHost(host,project,{execute:true});assert.equal(r.status,'installed_layout_verified');assert.ok(r.integrity.files>=60);assert.equal(r.hostExecution,'not_run');}));
