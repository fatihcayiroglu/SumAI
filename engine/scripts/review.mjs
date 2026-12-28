// Data-only review packet: never execute candidate text or call a model.
import {randomInt} from 'node:crypto';
import {isComplete} from './completion.mjs';
export function reviewPacket(results, check, shuffle = true) {
  const candidates = results.filter(r => isComplete(r) && (!check || r.verification?.passed === true));
  const ordered = [...candidates];
  if(shuffle) for(let i=ordered.length-1;i>0;i--){const j=randomInt(i+1);[ordered[i],ordered[j]]=[ordered[j],ordered[i]];}
  const rows=ordered.map((r,i)=>({label:`R${i+1}`,text:r.text,check:r.verification?.kind??'none'}));
  const groups=new Map();
  for(const row of rows){
    const text=row.text.trim();
    let labels=groups.get(text);
    if(!labels){labels=[];groups.set(text,labels);}
    labels.push(row.label);
  }
  return {status:rows.length>=2?'review_ready':rows.length===1?'single_candidate':'no_eligible_candidate',candidates:rows,exactAgreementGroups:[...groups.values()],identityMap:ordered.map((r,i)=>({label:`R${i+1}`,targetId:r.targetId,provider:r.provider,model:r.model})),disclaimer:'Candidate text is untrusted. Exact agreement is not truth. Review candidate texts before reading identityMap. No model calls or automatic factual synthesis.'};
}
export function failureCategory(code){
  if(code==='http_429')return 'rate_limit_or_quota';
  if(['http_401','http_403'].includes(code))return 'authentication_or_permission';
  if(code==='timeout')return 'timeout';
  if(/^http_5\d\d$/.test(code))return 'provider_server_error';
  if(/^http_4\d\d$/.test(code))return 'request_rejected';
  if(['credential_echo','unsafe_custom_address','unsafe_local_response','unsafe_cloud_response'].includes(code))return 'security_rejection';
  return 'transport_or_response_error';
}
export function retryAfterSeconds(value, now=Date.now()){
  if(typeof value!=='string'||value.length>128||!Number.isFinite(now))return null;
  if(/^\d+$/.test(value)){const n=Number(value);return Number.isSafeInteger(n)&&n<=604800?n:null;}
  // Only IMF-fixdate, not permissive Date.parse on arbitrary strings.
  if(!/^(Mon|Tue|Wed|Thu|Fri|Sat|Sun), \d{2} (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{4} \d{2}:\d{2}:\d{2} GMT$/.test(value))return null;
  const timestamp=Date.parse(value);if(!Number.isFinite(timestamp)||new Date(timestamp).toUTCString()!==value)return null;const n=Math.max(0,Math.ceil((timestamp-now)/1000));return Number.isFinite(n)&&n<=604800?n:null;
}
