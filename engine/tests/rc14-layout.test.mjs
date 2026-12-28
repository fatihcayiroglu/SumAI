import test from 'node:test';
import assert from 'node:assert/strict';
import {safePath,validatePortablePaths} from '../scripts/integrity.mjs';
import {hostPlan,checkLayout} from '../scripts/host-layout.mjs';
import {mkdtemp,mkdir,writeFile,rm} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {createHash} from 'node:crypto';
for(const p of ['CON','scripts/AUX.txt','NUL.mjs','COM1','lPt9.txt','a.','scripts./a','a/../b','a:b'])test('reject nonportable '+p,()=>assert.equal(safePath(p),false));
for(const paths of [['a','A'],['scripts/a','Scripts/b'],['a','a/b'],['a/b','a'],['a','a'],['MANIFEST.sha256','manifest.sha256']])test('reject path collision '+paths.join(','),()=>assert.throws(()=>validatePortablePaths(paths)));
test('allow shared exact directory prefixes',()=>validatePortablePaths(['scripts/a','scripts/b','SKILL.md','COM10.txt']));
for(const [host,dir] of [['claude-code','.claude'],['codex','.agents'],['cursor','.cursor']]){
 test('plan '+host,()=>{assert.equal(hostPlan(host).relativeDirectory,dir+'/skills/sumai-agent');assert.equal(hostPlan(host).hostExecution,'not_run');});
 test('validate '+host+' installed fixture',async()=>{const project=await mkdtemp(join(tmpdir(),'sumai-layout-'));try{const root=join(project,dir,'skills','sumai-agent');await mkdir(root,{recursive:true});const skill='---\nname: sumai-agent\ndescription: Fixture\n---\n';await writeFile(join(root,'SKILL.md'),skill);await writeFile(join(root,'MANIFEST.sha256'),createHash('sha256').update(skill).digest('hex')+'  SKILL.md\n');const r=await checkLayout(host,project);assert.equal(r.status,'layout_verified');assert.equal(r.hostExecution,'not_run');await writeFile(join(root,'SKILL.md'),'tampered');await assert.rejects(checkLayout(host,project));}finally{await rm(project,{recursive:true,force:true});}});
}
test('reject unsupported host',()=>assert.throws(()=>hostPlan('__proto__')));
test('reject relative project',()=>assert.rejects(checkLayout('codex','relative')));
test('reject missing layout',async()=>{const p=await mkdtemp(join(tmpdir(),'sumai-layout-'));try{await assert.rejects(checkLayout('cursor',p));}finally{await rm(p,{recursive:true,force:true});}});
