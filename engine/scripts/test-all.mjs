// Portable offline test runner; explicit paths instead of shell glob expansion.
import {readdirSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {join} from 'node:path';
import {spawnSync} from 'node:child_process';
// Match preflight's minimal environment when invoked directly. This cannot undo
// options already applied to the current Node process before startup.
const allow=['PATH','Path','SystemRoot','WINDIR','TEMP','TMP','TMPDIR','HOME','USERPROFILE','COMSPEC'];
const env=Object.fromEntries(allow.filter(k=>typeof process.env[k]==='string').map(k=>[k,process.env[k]]));
const dir=fileURLToPath(new URL('../tests/',import.meta.url));
const tests=readdirSync(dir,{withFileTypes:true}).filter(e=>e.isFile()&&e.name.endsWith('.test.mjs')).map(e=>join(dir,e.name)).sort();
if(!tests.length){console.error('No test files found');process.exitCode=1;}
else{const result=spawnSync(process.execPath,['--test','--test-reporter=tap',...tests],{stdio:'inherit',shell:false,env});process.exitCode=result.status??1;}
