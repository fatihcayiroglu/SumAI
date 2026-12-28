import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,writeFile,rm,truncate} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {createHash} from 'node:crypto';
import {safePath,validatePortablePaths,verifyPackage} from '../scripts/integrity.mjs';
import {installHost} from '../scripts/host-install.mjs';
const digest=b=>createHash('sha256').update(b).digest('hex');
const skill='---\nname: sumai-agent\ndescription: Fixture\n---\n';
async function fixture(sizes,fn){const dir=await mkdtemp(join(tmpdir(),'sumai-size-'));try{const root=join(dir,'source');await import('node:fs/promises').then(m=>m.mkdir(root));await writeFile(join(root,'SKILL.md'),skill);const entries=[`${digest(skill)}  SKILL.md`];for(let i=0;i<sizes.length;i++){const name=`sample${i}.bin`;await writeFile(join(root,name),'');await truncate(join(root,name),sizes[i]);entries.push(`${digest(Buffer.alloc(sizes[i]))}  ${name}`);}await writeFile(join(root,'MANIFEST.sha256'),entries.join('\n')+'\n');await fn(root,dir);}finally{await rm(dir,{recursive:true,force:true});}}
test('portable path length boundary',()=>{assert.equal(safePath('a'.repeat(240)),true);assert.equal(safePath('a'.repeat(241)),false);});
test('reject aggregate long relative path',()=>assert.throws(()=>validatePortablePaths(['a'.repeat(120)+'/'+'b'.repeat(120)])));
test('allow bounded nested path',()=>assert.doesNotThrow(()=>validatePortablePaths(['a'.repeat(119)+'/'+'b'.repeat(120)])));
test('reject oversized single file with correct digest',()=>fixture([8_000_001],root=>assert.rejects(verifyPackage(root),/package_integrity_failed/)));
test('reject expanded payload over aggregate limit despite valid hashes',()=>fixture(Array(7).fill(8_000_000),root=>assert.rejects(verifyPackage(root),/package_integrity_failed/)));
test('accept exact aggregate boundary',()=>fixture([...Array(6).fill(8_000_000),2_000_000-Buffer.byteLength(skill)],async root=>assert.equal((await verifyPackage(root)).files,8)));
test('reject one byte over exact aggregate boundary',()=>fixture([...Array(6).fill(8_000_000),2_000_001-Buffer.byteLength(skill)],root=>assert.rejects(verifyPackage(root),/package_integrity_failed/)));
test('installer rejects oversized source before creating layout',()=>fixture(Array(7).fill(8_000_000),async(root,dir)=>{const {mkdir,readdir}=await import('node:fs/promises');const project=join(dir,'project');await mkdir(project);await assert.rejects(installHost('codex',project,{source:root,execute:true}),/package_integrity_failed/);assert.deepEqual(await readdir(project),[]);}));
test('RC87 file-count boundary: 300 files accepted, 301 rejected',async()=>{
  await fixture(Array(298).fill(1),async root=>assert.equal((await verifyPackage(root)).files,299)); // 300 on disk; the count excludes the manifest
  await fixture(Array(299).fill(1),root=>assert.rejects(verifyPackage(root),/package_integrity_failed/));
});
