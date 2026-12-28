import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,link,unlink,rm,readFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import {verifyPackage} from '../scripts/integrity.mjs';
import {installHost} from '../scripts/host-install.mjs';
import {checkInstalledRelease} from '../scripts/host-layout.mjs';
import {removeHost} from '../scripts/host-remove.mjs';
const skill='---\nname: sumai-agent\ndescription: Fixture\n---\nFixture\n';
async function fixture(fn){const root=await mkdtemp(join(tmpdir(),'sumai-link-'));try{
  const source=join(root,'source'),project=join(root,'project');await mkdir(source);await mkdir(project);
  await writeFile(join(source,'SKILL.md'),skill);await writeFile(join(source,'MANIFEST.sha256'),createHash('sha256').update(skill).digest('hex')+'  SKILL.md\n');
  await fn({root,source,project});
}finally{await rm(root,{recursive:true,force:true});}}
const installed=project=>join(project,'.agents','skills','sumai-agent');
test('ordinary independent files verify',()=>fixture(async({source})=>{assert.equal((await verifyPackage(source)).files,1);}));
test('external hard link to payload is rejected',()=>fixture(async({root,source})=>{await link(join(source,'SKILL.md'),join(root,'alias'));await assert.rejects(verifyPackage(source),/package_integrity_failed/);}));
test('external hard link to manifest is rejected',()=>fixture(async({root,source})=>{await link(join(source,'MANIFEST.sha256'),join(root,'alias'));await assert.rejects(verifyPackage(source),/package_integrity_failed/);}));
test('install rejects linked source before creating skill',()=>fixture(async({root,source,project})=>{await link(join(source,'SKILL.md'),join(root,'alias'));await assert.rejects(installHost('codex',project,{source,execute:true}));await assert.rejects(readFile(join(installed(project),'SKILL.md')),{code:'ENOENT'});}));
test('separate directories sharing physical file cannot verify as independent',()=>fixture(async({source,project})=>{await installHost('codex',project,{source,execute:true});const p=join(installed(project),'SKILL.md');await unlink(p);await link(join(source,'SKILL.md'),p);await assert.rejects(checkInstalledRelease('codex',project,source));}));
test('removal rejects aliased installation and leaves both files intact',()=>fixture(async({root,source,project})=>{await installHost('codex',project,{source,execute:true});const p=join(installed(project),'SKILL.md'),alias=join(root,'alias');await link(p,alias);await assert.rejects(removeHost('codex',project,{source,execute:true}));assert.equal(await readFile(p,'utf8'),skill);assert.equal(await readFile(alias,'utf8'),skill);}));
test('unlinking external alias restores valid inventory',()=>fixture(async({root,source})=>{const p=join(root,'alias');await link(join(source,'SKILL.md'),p);await unlink(p);assert.equal((await verifyPackage(source)).files,1);}));
