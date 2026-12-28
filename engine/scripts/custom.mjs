import {domainToASCII,domainToUnicode} from 'node:url';
import {snapshotEnv} from './request-data.mjs';
// The buyer's environment is a trust boundary, not agent/model supplied input.
// This is endpoint pinning by configuration, NOT DNS or network sandboxing.
const invalid=()=>Object.assign(new Error('invalid_custom_endpoint'),{code:'invalid_custom_endpoint'});
export function customEndpoint(env=process.env){
  env=snapshotEnv(env);
  const raw=env.SUMAI_CUSTOM_ENDPOINT, host=env.SUMAI_CUSTOM_TRUSTED_HOST;
  if(typeof raw!=='string'||typeof host!=='string'||raw.length>512||host.length>253||!/^([a-z][a-z0-9-]*\.)+[a-z][a-z0-9-]*$/.test(host)||host.split('.').some(x=>x.length>63||x.endsWith('-'))||/\.(local|localhost|internal|test|invalid|example|onion)$/.test(host))throw invalid();
  // Canonical HTTPS, default port, one fixed path, no encoded characters/credentials/query/fragment.
  if(raw!==`https://${host}/v1/chat/completions`)throw invalid();
  // The transport uses WHATWG URL parsing. Reject malformed ASCII IDNA labels
  // and any normalization here too, so offline plans cannot approve an unusable URL.
  let parsed;
  try{parsed=new URL(raw);}catch{throw invalid();}
  if(parsed.href!==raw||parsed.hostname!==host)throw invalid();
  // Some Node/WHATWG URL versions preserve invalid ACE labels verbatim.
  // Require every ACE label to actually decode and round-trip independently.
  for(const label of host.split('.'))if(label.startsWith('xn--')){
    const decoded=domainToUnicode(label);
    if(!decoded||decoded===label||!/[^\x00-\x7f]/.test(decoded)||domainToASCII(decoded)!==label)throw invalid();
  }
  return raw;
}
