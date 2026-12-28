import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,writeFile,readFile,rm} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {createHash} from 'node:crypto';
import {installHost} from '../scripts/host-install.mjs';
import {hostSmoke} from '../scripts/host-smoke.mjs';
import {release} from '../scripts/release-info.mjs';
const hosts=['claude-code','codex','cursor'];
async function project(fn){const dir=await mkdtemp(join(tmpdir(),'sumai Türkçe space '));try{await fn(dir);}finally{await rm(dir,{recursive:true,force:true});}}
for(const host of hosts)test('installed offline CLI smoke '+host,()=>project(async dir=>{const r=await installHost(host,dir,{execute:true});const smoke=await hostSmoke(host,dir);assert.equal(smoke.status,'installed_cli_smoke_pass');assert.equal(smoke.version,release.version);assert.equal(smoke.manifestSha256,r.integrity.manifestSha256);assert.equal(smoke.hostExecution,'not_run');assert.equal(smoke.liveProviders,'not_run');assert.deepEqual(smoke.checks,{layout:'pass',quickstart:'pass',racePlan:'pass',acceptancePlan:'pass'});}));
test('missing install fails',()=>project(async dir=>{await assert.rejects(hostSmoke('codex',dir));}));
test('unknown host fails',()=>project(async dir=>{await assert.rejects(hostSmoke('unknown',dir));}));
test('tampered installed script fails before execution',()=>project(async dir=>{await installHost('codex',dir,{execute:true});await writeFile(join(dir,'.agents','skills','sumai-agent','scripts','race.mjs'),'throw new Error("tampered");');await assert.rejects(hostSmoke('codex',dir));}));
test('self-consistent different install rejected',()=>project(async dir=>{const root=join(dir,'.agents','skills','sumai-agent');await mkdir(root,{recursive:true});const skill='---\nname: sumai-agent\ndescription: fixture\n---\n';await writeFile(join(root,'SKILL.md'),skill);await writeFile(join(root,'MANIFEST.sha256'),createHash('sha256').update(skill).digest('hex')+'  SKILL.md\n');await assert.rejects(hostSmoke('codex',dir));}));
test('different valid manifest rejected even with all scripts',()=>project(async dir=>{await installHost('codex',dir,{execute:true});const root=join(dir,'.agents','skills','sumai-agent'),file=join(root,'SKILL.md'),old=await readFile(file,'utf8'),next=old+'\nchanged\n';await writeFile(file,next);const manifest=join(root,'MANIFEST.sha256');await writeFile(manifest,(await readFile(manifest,'utf8')).replace(createHash('sha256').update(old).digest('hex'),createHash('sha256').update(next).digest('hex')));await assert.rejects(hostSmoke('codex',dir));}));
