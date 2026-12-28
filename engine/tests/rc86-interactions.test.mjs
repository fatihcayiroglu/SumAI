import test from 'node:test';
import assert from 'node:assert/strict';
import {generateKeyPairSync} from 'node:crypto';
import {mkdtemp,rm,readFile,readdir,mkdir,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import {signEntitlement} from '../scripts/license.mjs';
import {createUsageAccount} from '../scripts/usage-accounting.mjs';
import {executeGatedTask} from '../scripts/commercial-gate.mjs';
import {halfOpenGate} from '../scripts/resilience.mjs';
import {installHost,recoverHostInstall} from '../scripts/host-install.mjs';
import {upgradeHost} from '../scripts/host-upgrade.mjs';
import {upgradeStatus} from '../scripts/host-upgrade-status.mjs';
import {fileURLToPath} from 'node:url';
// RC86: how the circuit, durability and install changes meet usage accounting,
// the commercial gate, provider execution and the host lifecycle.
const {publicKey,privateKey}=generateKeyPairSync('ed25519');
const NOW=1_800_000_000_000;
const envelope=signEntitlement({schemaVersion:1,licenseId:'lic-rc86',plan:'free',issuedAt:NOW-1000,expiresAt:NOW+86_400_000,keyId:'k1',deviceId:null},privateKey,'k1');
const licenseOptions={publicKeys:{k1:publicKey},nowMs:NOW,graceMs:0};
const fail=code=>Object.assign(new Error(code),{code});
async function inTemp(fn){const dir=await mkdtemp(join(tmpdir(),'sumai-rc86-'));try{return await fn(dir);}finally{await rm(dir,{recursive:true,force:true});}}
// A directory flush that fails on chosen calls (1 = reserve, 2 = commit/release, ...).
const flaky=failing=>{let n=0;return async()=>failing.includes(++n)?{status:'failed',code:'EIO'}:{status:'synced'};};
const gate=(account,more={})=>executeGatedTask({taskId:'t86',envelope,licenseOptions,account,estimateUsd:0,...more});
const stateOf=async path=>JSON.parse(await readFile(path,'utf8'));
test('a reservation whose durability cannot be confirmed never reaches the provider',()=>inTemp(async dir=>{
  const path=join(dir,'usage.json');let calls=0;
  const account=createUsageAccount({path,planId:'free',directorySync:flaky([1])});
  await assert.rejects(gate(account,{execute:async()=>{calls++;return 'x';}}),{code:'usage_durability_failed'});
  assert.equal(calls,0);
  // The reservation stays on disk (conservative), so a retry under the same task id cannot double-run it.
  assert.equal((await stateOf(path)).reservations.length,1);
  const retry=await gate(account,{execute:async()=>{calls++;return 'x';}});
  assert.equal(retry.status,'already_reserved');assert.equal(retry.executed,false);assert.equal(calls,0);
}));
test('a release after an unsuccessful task still reports that the task ran',()=>inTemp(async dir=>{
  const path=join(dir,'usage.json');
  const account=createUsageAccount({path,planId:'free',directorySync:flaky([2])});
  const error=await gate(account,{execute:async()=>({answer:'partial'}),success:()=>false}).then(()=>assert.fail('released'),e=>e);
  assert.equal(error.code,'usage_durability_failed');assert.equal(error.executed,true);assert.equal(error.taskId,'t86');assert.deepEqual(error.result,{answer:'partial'});
}));
test('a commit whose durability cannot be confirmed keeps the result and counts the usage',()=>inTemp(async dir=>{
  const path=join(dir,'usage.json');
  const account=createUsageAccount({path,planId:'free',directorySync:flaky([2])});
  const error=await gate(account,{execute:async()=>({answer:42})}).then(()=>assert.fail('committed'),e=>e);
  assert.equal(error.code,'usage_durability_failed');assert.equal(error.executed,true);assert.deepEqual(error.result,{answer:42});
  const state=await stateOf(path);assert.equal(state.reservations.length,0);assert.equal(state.commits.length,1);
}));
test('where the platform cannot flush directories the gate completes and says the guarantee is content only',()=>inTemp(async dir=>{
  const account=createUsageAccount({path:join(dir,'usage.json'),planId:'free',directorySync:async()=>({status:'unsupported',code:'EPERM'})});
  const r=await gate(account,{execute:async()=>'ok'});
  assert.equal(r.status,'completed');
  for(const d of [r.reservation.durability,r.commit.durability]){assert.equal(d.directory,'unsupported');assert.equal(d.guarantee,'content_only');}
}));
test('provider results that finish after the circuit opened cannot close it under concurrent load',async()=>{
  let now=0;const g=halfOpenGate({failureThreshold:2,cooldownMs:100,now:()=>now});
  // Ten requests are admitted while closed; the provider then fails twice and the circuit opens.
  const early=Array.from({length:10},()=>g.allow('p'));assert.ok(early.every(a=>a.allowed));
  g.record('p',{success:false,ticket:early[0].ticket});g.record('p',{success:false,ticket:early[1].ticket});
  assert.equal(g.allow('p').allowed,false);
  now=150;const probe=g.allow('p');assert.equal(probe.state,'half_open');assert.equal(g.allow('p').allowed,false);
  // The eight slow, pre-open calls now succeed concurrently: none may settle the probe or close the circuit.
  const late=await Promise.all(early.slice(2).map(async a=>{await new Promise(r=>setImmediate(r));return g.record('p',{success:true,ticket:a.ticket});}));
  assert.ok(late.every(r=>r.stale===true));assert.equal(g.allow('p').allowed,false);
  g.record('p',{success:false,ticket:probe.ticket});assert.equal(g.allow('p').allowed,false);
});
test('install recovery never touches an upgrade workspace or its retained previous release',()=>inTemp(async root=>{
  const source=fileURLToPath(new URL('../',import.meta.url));
  const p=join(root,'project'),old=join(root,'old');await mkdir(p);await mkdir(old);
  const content='---\nname: sumai-agent\ndescription: Previous fixture\n---\nPrevious release\n';
  await writeFile(join(old,'SKILL.md'),content);await writeFile(join(old,'MANIFEST.sha256'),createHash('sha256').update(content).digest('hex')+'  SKILL.md\n');
  await installHost('codex',p,{source:old,execute:true});
  const up=await upgradeHost('codex',p,old,{source,execute:true});
  const before=(await readdir(p)).sort();
  const r=await recoverHostInstall('codex',p,{execute:true});
  assert.deepEqual(r.workspaces,[]);assert.deepEqual((await readdir(p)).sort(),before);
  assert.equal((await upgradeStatus('codex',p,up.workspace,old,source)).observation!==undefined,true);
}));
