// Privacy-aware target admission (RC87). Pure: no I/O, no network, no clock of its own.
//
// A privacy policy is applied to the complete approved target list before routing, so it
// covers every dispatch path that can reach a provider: parallel races, fallback order,
// retries (which reuse the same admitted targets) and separately approved judge calls.
// It never reorders targets and never adds one; it only admits or refuses.
//
// Data-handling properties of cloud providers (training use, retention, zero data
// retention) cannot be observed by SumAI. They are admitted only from an explicit operator
// attestation that names its source and the date it was checked. The report calls them
// operator_attested, never verified by SumAI. A missing, stale or insufficient attestation
// fails closed: an unverified privacy claim never silently passes.
import {PROVIDERS,isLocalProvider} from './providers.mjs';
const fail=code=>Object.assign(new Error(code),{code});
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const exactKeys=(x,allowed)=>object(x)&&Object.keys(x).every(k=>allowed.includes(k));
const int=(n,min,max)=>Number.isSafeInteger(n)&&n>=min&&n<=max;
const MODES=['local_only','allowlist'];
const SOURCES=['contract','data_processing_agreement','account_setting','provider_documentation'];
const DAY=86400000;
export const PRIVACY_DISCLAIMER='Cloud data-handling properties are operator attestations with a named source and check date; SumAI records and enforces them but cannot independently verify a provider\'s conduct. Local targets are admitted because their endpoints are loopback-only.';
function date(value){
  if(typeof value!=='string'||!/^\d{4}-\d{2}-\d{2}$/.test(value))return null;
  const t=Date.parse(value+'T00:00:00Z');
  return Number.isFinite(t)&&new Date(t).toISOString().slice(0,10)===value?t:null;
}
function attestation(raw){
  if(!exactKeys(raw,['noTraining','zeroDataRetention','retentionDays','source','checkedAt','reference']))throw fail('invalid_privacy_policy');
  for(const k of ['noTraining','zeroDataRetention','retentionDays','source','checkedAt'])if(!Object.hasOwn(raw,k))throw fail('invalid_privacy_policy');
  if(typeof raw.noTraining!=='boolean'||typeof raw.zeroDataRetention!=='boolean')throw fail('invalid_privacy_policy');
  if(raw.retentionDays!==null&&!int(raw.retentionDays,0,3650))throw fail('invalid_privacy_policy');
  if(raw.zeroDataRetention&&raw.retentionDays!==null&&raw.retentionDays!==0)throw fail('invalid_privacy_policy');
  if(!SOURCES.includes(raw.source)||date(raw.checkedAt)===null)throw fail('invalid_privacy_policy');
  if(raw.reference!==undefined&&(typeof raw.reference!=='string'||!raw.reference.trim()||raw.reference.length>200||/[\x00-\x1f]/.test(raw.reference)))throw fail('invalid_privacy_policy');
  return {noTraining:raw.noTraining,zeroDataRetention:raw.zeroDataRetention,retentionDays:raw.retentionDays,source:raw.source,checkedAt:raw.checkedAt,...(raw.reference!==undefined?{reference:raw.reference}:{})};
}
// Validate the policy shape once. Returns a normalized, frozen policy or undefined.
export function validatePrivacyPolicy(raw){
  if(raw===undefined)return undefined;
  if(!exactKeys(raw,['mode','allowedProviders','requirements','attestations','maxAttestationAgeDays'])||!MODES.includes(raw.mode))throw fail('invalid_privacy_policy');
  const providers=raw.allowedProviders;
  if(raw.mode==='allowlist'){
    if(!Array.isArray(providers)||providers.length<1||providers.length>Object.keys(PROVIDERS).length||providers.some(p=>typeof p!=='string'||!Object.hasOwn(PROVIDERS,p)||PROVIDERS[p].mode==='agensi')||new Set(providers).size!==providers.length)throw fail('invalid_privacy_policy');
  }else if(providers!==undefined)throw fail('invalid_privacy_policy');
  const req=raw.requirements??{};
  if(!exactKeys(req,['noTraining','zeroDataRetention','maxRetentionDays']))throw fail('invalid_privacy_policy');
  if(req.noTraining!==undefined&&req.noTraining!==true)throw fail('invalid_privacy_policy');
  if(req.zeroDataRetention!==undefined&&req.zeroDataRetention!==true)throw fail('invalid_privacy_policy');
  if(req.maxRetentionDays!==undefined&&!int(req.maxRetentionDays,0,3650))throw fail('invalid_privacy_policy');
  const attestations={};
  if(raw.attestations!==undefined){
    if(!object(raw.attestations))throw fail('invalid_privacy_policy');
    for(const [p,a] of Object.entries(raw.attestations)){
      if(!Object.hasOwn(PROVIDERS,p)||isLocalProvider(p)||PROVIDERS[p].mode==='agensi')throw fail('invalid_privacy_policy');
      if(raw.mode==='allowlist'&&!providers.includes(p))throw fail('invalid_privacy_policy');
      attestations[p]=attestation(a);
    }
  }
  if(raw.mode==='local_only'&&Object.keys(attestations).length)throw fail('invalid_privacy_policy');
  const maxAge=raw.maxAttestationAgeDays??180;
  if(!int(maxAge,1,3650))throw fail('invalid_privacy_policy');
  return Object.freeze({mode:raw.mode,allowedProviders:raw.mode==='allowlist'?Object.freeze([...providers]):null,requirements:Object.freeze({noTraining:req.noTraining===true,zeroDataRetention:req.zeroDataRetention===true,maxRetentionDays:req.maxRetentionDays??null}),attestations:Object.freeze(attestations),maxAttestationAgeDays:maxAge});
}
// Admit every target or refuse the whole request with the first violation, before any dispatch.
export function admitTargets(policy,targets,nowMs){
  if(policy===undefined)return null;
  if(!Number.isSafeInteger(nowMs)||nowMs<0)throw fail('invalid_time');
  const decisions=[];
  for(const t of targets){
    const local=isLocalProvider(t.provider);
    if(local){decisions.push({targetId:t.targetId,provider:t.provider,basis:'loopback_local_endpoint'});continue;}
    if(policy.mode==='local_only')throw Object.assign(fail('privacy_local_only_violation'),{targetId:t.targetId,provider:t.provider});
    if(!policy.allowedProviders.includes(t.provider))throw Object.assign(fail('privacy_provider_not_allowed'),{targetId:t.targetId,provider:t.provider});
    const a=policy.attestations[t.provider];
    const required=policy.requirements.noTraining||policy.requirements.zeroDataRetention||policy.requirements.maxRetentionDays!==null;
    if(!a){
      // A cloud provider may be allowlisted without data-handling requirements, but the report
      // never implies any data-handling property for it.
      if(required)throw Object.assign(fail('privacy_unverified_provider'),{targetId:t.targetId,provider:t.provider});
      decisions.push({targetId:t.targetId,provider:t.provider,basis:'operator_allowlist_only',dataHandling:'not_attested'});continue;
    }
    const age=nowMs-date(a.checkedAt);
    if(age<0||age>policy.maxAttestationAgeDays*DAY)throw Object.assign(fail('privacy_attestation_stale'),{targetId:t.targetId,provider:t.provider,checkedAt:a.checkedAt});
    const unmet=[];
    if(policy.requirements.noTraining&&!a.noTraining)unmet.push('noTraining');
    if(policy.requirements.zeroDataRetention&&!a.zeroDataRetention)unmet.push('zeroDataRetention');
    if(policy.requirements.maxRetentionDays!==null){
      const days=a.zeroDataRetention?0:a.retentionDays;
      if(days===null||days>policy.requirements.maxRetentionDays)unmet.push('maxRetentionDays');
    }
    if(unmet.length)throw Object.assign(fail('privacy_requirement_not_met'),{targetId:t.targetId,provider:t.provider,unmet});
    decisions.push({targetId:t.targetId,provider:t.provider,basis:'operator_attested',dataHandling:{...a}});
  }
  return {mode:policy.mode,requirements:{...policy.requirements},decisions,scope:'all_dispatch_paths_including_fallback_retry_and_judge',disclaimer:PRIVACY_DISCLAIMER};
}
// Two policies are equal when their normalized form is equal; used to bind a judge to the race policy.
export function samePrivacyPolicy(a,b){
  return JSON.stringify(a??null)===JSON.stringify(b??null);
}
