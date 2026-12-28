import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const read=name=>readFileSync(new URL('../references/'+name,import.meta.url),'utf8');
const final=read('ci-final-template.yml'), regression=read('ci-matrix-template.yml'), provenance=read('ci-action-pins.md');
const pins={checkout:'df4cb1c069e1874edd31b4311f1884172cec0e10','setup-node':'820762786026740c76f36085b0efc47a31fe5020','upload-artifact':'bbbca2ddaa5d8feaa63e36b76fdaad77386f024f','download-artifact':'3e5f45b2cfb9172054b4087a40e8e0b5a5461e7c'};
for(const [name,body,count] of [['final',final,7],['regression',regression,2]]) test(`${name} uses only the reviewed immutable action references`,()=>{
 const actions=[...body.matchAll(/^\s*- uses: actions\/([^@\s]+)@([^\s]+)/gm)];
 assert.equal(actions.length,count);assert.equal([...body.matchAll(/\buses:/g)].length,count);
 for(const [,name,sha] of actions){assert.match(sha,/^[a-f0-9]{40}$/);assert.equal(sha,pins[name]);assert.ok(provenance.includes(sha));}
});
test('both final jobs reject reruns before checkout',()=>{const jobs=final.split(/\n  (?:environment|acceptance):\n/).slice(1);assert.equal(jobs.length,2);for(const job of jobs){assert.match(job,/steps:\n      - name: Require a fresh workflow run\n        if: github\.run_attempt != '1'\n        shell: bash\n        run: \|\n[^\n]+\n          exit 1\n      - uses: actions\/checkout@/);}});
test('final remains manual, private and read-only',()=>{assert.match(final,/\non:\n  workflow_dispatch:\npermissions:\n  contents: read\njobs:/);assert.equal([...final.matchAll(/if: github\.event\.repository\.private == true/g)].length,2);assert.match(final,/needs: environment/);});
test('checkout credential persistence and dependency caching remain disabled',()=>{for(const body of [final,regression]){for(const name of ['checkout','setup-node']){const actions=body.split(new RegExp('uses: actions/'+name+'@')).slice(1);for(const step of actions){const config=step.split(/\n      - /)[0];assert.ok(config.includes(name==='checkout'?'persist-credentials: false':'package-manager-cache: false'));}}}});
test('final exact runtime matrix and separate reports preserved',()=>{assert.match(final,/platform: \[linux, win32, darwin\]/);assert.match(final,/node: \['22\.24\.0', '24\.24\.0', '26\.15\.0'\]/);assert.match(final,/merge-multiple: false/);assert.match(final,/evidence-collect\.mjs reports > matrix-summary\.json/);});
// RC86: both templates assume the same checkout layout, with the release under package/.
test('templates agree on the package/ checkout layout',()=>{
 for(const body of [final,regression]){
  const commands=[...body.matchAll(/node (\S+\.mjs)/g)].map(m=>m[1]);assert.ok(commands.length>0);
  for(const c of commands)assert.match(c,/^package\/scripts\/[a-z0-9-]+\.mjs$/);
  for(const [,p] of body.matchAll(/^\s+- '([^']+)'$/gm))assert.ok(p==='package/**'||p.startsWith('.github/workflows/'),p);
 }
 assert.match(regression,/      - 'package\/\*\*'\n      - '\.github\/workflows\/sumai-regression\.yml'/);
 assert.doesNotMatch(regression,/'scripts\/\*\*'|'tests\/\*\*'/);
});
