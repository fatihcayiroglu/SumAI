import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,readFile,rm,lstat,readdir} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {swapDirectories} from '../scripts/host-upgrade.mjs';
async function fixture(fn){
 const root=await mkdtemp(join(tmpdir(),'sumai swap '));
 try{const dest=join(root,'active'),staged=join(root,'staged'),backup=join(root,'backup');
 await mkdir(dest);await mkdir(staged);await writeFile(join(dest,'old'),'old');await writeFile(join(staged,'new'),'new');await fn({dest,staged,backup});
 }finally{await rm(root,{recursive:true,force:true});}
}
test('occupied empty backup is not replaced',()=>fixture(async f=>{
 await mkdir(f.backup);
 assert.equal(await swapDirectories(f.dest,f.staged,f.backup,async()=>{}),'upgrade_not_swapped');
 assert.equal(await readFile(join(f.dest,'old'),'utf8'),'old');
 assert.equal(await readFile(join(f.staged,'new'),'utf8'),'new');
 assert.deepEqual(await readdir(f.backup),[]);
}));
test('occupied empty staged path prevents rollback overwrite',()=>fixture(async f=>{
 assert.equal(await swapDirectories(f.dest,f.staged,f.backup,async()=>{await mkdir(f.staged);throw Error('fault');}),'upgrade_recovery_required');
 assert.equal(await readFile(join(f.backup,'old'),'utf8'),'old');
 assert.equal(await readFile(join(f.dest,'new'),'utf8'),'new');
 assert.deepEqual(await readdir(f.staged),[]);
}));
test('ordinary successful swap still retains prior release',()=>fixture(async f=>{
 assert.equal(await swapDirectories(f.dest,f.staged,f.backup,async()=>{}),'upgraded_layout_verified');
 assert.equal(await readFile(join(f.backup,'old'),'utf8'),'old');
 assert.equal(await readFile(join(f.dest,'new'),'utf8'),'new');
 await assert.rejects(lstat(f.staged),{code:'ENOENT'});
}));
