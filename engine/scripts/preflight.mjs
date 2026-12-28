// One-command release preflight. Runs only packaged offline/loopback tests.
import {spawnSync} from 'node:child_process';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {release} from './release-info.mjs';
import {verifyPackage} from './integrity.mjs';
import {doctor} from './doctor.mjs';
import {acceptancePlan} from './acceptance.mjs';
import {isMainModule} from './main-module.mjs';
const root=fileURLToPath(new URL('../',import.meta.url));
// The full suite takes 90 to 120 s on the GitHub Windows runners (RC88 CI); 120 s was exceeded
// once with every test passing. The budget limits a hung suite, it is not a test assertion.
export const REGRESSION_TIMEOUT_MS=240000;
// Reasons the CLI may print. Fixed codes only, never error text from elsewhere.
export const PREFLIGHT_REASONS=Object.freeze(new Set(['invalid_option','invalid_test_summary','local_plan_failed','regression_failed','regression_timeout','release_test_count_mismatch','unsupported_runtime']));
export function testSummary(result){
  if(result?.error?.code==='ETIMEDOUT')throw new Error('regression_timeout');
  if(result.status!==0||result.error||typeof result.stdout!=='string')throw new Error('regression_failed');
  const summary={};
  for(const k of ['tests','pass','fail','cancelled','skipped','todo']){
    const matches=[...result.stdout.matchAll(new RegExp('^# '+k+' (\\d+)\\r?$','gm'))];
    if(matches.length!==1)throw new Error('invalid_test_summary');
    summary[k]=Number(matches[0][1]);
    if(!Number.isSafeInteger(summary[k]))throw new Error('invalid_test_summary');
  }
  if(summary.tests<342||summary.pass!==summary.tests||['fail','cancelled','skipped','todo'].some(k=>summary[k]!==0))throw new Error('regression_failed');
  return summary;
}
export async function preflight(){
  const integrity=await verifyPackage(root);
  const runtime=doctor({},process.versions.node);
  if(!runtime.runtimeSupported)throw new Error('unsupported_runtime');
  const local=acceptancePlan({provider:'ollama',model:'fixture-model'},{});
  if(local.status!=='planned'||local.plannedCloudCalls!==0||local.execution!=='not_run')throw new Error('local_plan_failed');
  // Deliberately do not inherit provider credentials, NODE_OPTIONS or arbitrary environment settings.
  const allow=['PATH','Path','SystemRoot','WINDIR','TEMP','TMP','TMPDIR','HOME','USERPROFILE','COMSPEC'];
  const env=Object.fromEntries(allow.filter(k=>typeof process.env[k]==='string').map(k=>[k,process.env[k]]));
  const result=spawnSync(process.execPath,[fileURLToPath(new URL('./test-all.mjs',import.meta.url))],{cwd:root,env,encoding:'utf8',timeout:REGRESSION_TIMEOUT_MS,maxBuffer:8_000_000,shell:false});
  const regression=testSummary(result);if(regression.tests!==release.testCount)throw new Error('release_test_count_mismatch');
  return {status:'offline_preflight_pass',version:release.version,recordedAt:new Date().toISOString(),environment:{platform:process.platform,arch:process.arch,node:process.versions.node},integrity,regression,localPlan:'planned_not_run',liveProviders:'not_run',agentHosts:'not_run',marketplace:'not_verified',disclaimer:'Packaged fixtures and loopback only; not live inference, an independent audit, publisher authentication or commercial approval. Report is unsigned.'};
}
if(isMainModule(import.meta.url)){try{if(process.argv.length!==2)throw new Error('invalid_option');console.log(JSON.stringify(await preflight(),null,2));}catch(error){const reason=PREFLIGHT_REASONS.has(error?.message)?error.message:'unexpected';console.log(JSON.stringify({status:'error',error:'offline_preflight_failed',reason}));process.exitCode=1;}}
