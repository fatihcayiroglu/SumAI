import {snapshotRequest} from './request-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
// User-provided prior incident holds. Never read a state file or retry by itself.
const fail=()=>Object.assign(new Error('invalid_recovery'),{code:'invalid_recovery'});
const hard=new Set(['authentication_or_permission','security_rejection']);
const soft=new Set(['rate_limit_or_quota','provider_server_error','timeout','transport_or_response_error']);
export function validateRecovery(input,configs,now=Date.now()){
  if(input===undefined)return [];
  if(!Number.isSafeInteger(now)||now<0||now>253402300799999||!Array.isArray(input)||input.length>6||!hasDenseEntries(input))throw fail();
  input=snapshotRequest(input,'invalid_recovery');
  const seen=new Set();
  const fields=['provider','category','untilMs','allowProbe'];
  return input.map(record=>{
    if(!record||typeof record!=='object'||Array.isArray(record)||Object.keys(record).length!==fields.length)throw fail();
    const descriptors=Object.getOwnPropertyDescriptors(record);
    if(fields.some(k=>!Object.hasOwn(descriptors,k)||!descriptors[k].enumerable||!Object.hasOwn(descriptors[k],'value')))throw fail();
    const r=Object.fromEntries(fields.map(k=>[k,descriptors[k].value]));
    if(!configs.some(p=>p.id===r.provider)||seen.has(r.provider)||typeof r.allowProbe!=='boolean'||(!hard.has(r.category)&&!soft.has(r.category)))throw fail();
    seen.add(r.provider);
    if(hard.has(r.category)){if(r.untilMs!==null||r.allowProbe)throw fail();return {...r,decision:'manual_review_required'};}
    if(!Number.isSafeInteger(r.untilMs)||r.untilMs<0||r.untilMs>now+604800000)throw fail();
    return {...r,decision:r.untilMs>now?'cooldown_active':r.allowProbe?'single_probe':'probe_not_approved'};
  });
}
export function recoveryGate(entries){
  const byProvider=new Map(entries.map(e=>[e.provider,e]));const used=new Set();
  return {admit(provider){const e=byProvider.get(provider);if(!e)return null;if(e.decision!=='single_probe')return e.decision;if(used.has(provider))return 'recovery_probe_limit';used.add(provider);return null;},snapshot:()=>entries.map(e=>({...e,probeDispatched:used.has(e.provider)}))};
}
