// Commercial execution boundary: signed entitlement -> feature gate -> spend policy
// -> atomic usage reservation -> task execution -> commit or release.
// SECURITY NOTE: client-side license and usage checks are tamper-evident at best.
// Authoritative quota, founder-slot and payment enforcement belongs to the backend.
import {verifyEntitlement} from './license.mjs';
import {authorizeSpend} from './cost-policy.mjs';
import {PLANS} from './plans.mjs';
const ALL_FEATURES=new Set();
for(const plan of Object.values(PLANS)) for(const key of Object.keys(plan.features)) ALL_FEATURES.add(key);

const fail=code=>Object.assign(new Error(code),{code});
const ownValue=(object,key)=>{const d=Object.getOwnPropertyDescriptor(object,key);return d&&Object.hasOwn(d,'value')&&!d.get&&!d.set?d.value:undefined;};

export function entitlementFrom(envelope,options={}){
  const verification=verifyEntitlement(envelope,options);
  if(!verification.valid){const error=fail('entitlement_required');error.entitlementStatus=verification.status;error.reason=verification.reason??null;throw error;}
  return verification;
}

export async function executeGatedTask({taskId,advanced=false,envelope,licenseOptions={},account,estimateUsd,spentTodayUsd=0,spentThisMonthUsd=0,spendPolicy={},approved=false,feature,execute,success}={}){
  if(!account||typeof account.reserve!=='function'||typeof account.commit!=='function'||typeof account.release!=='function')throw fail('invalid_usage_account');
  if(typeof execute!=='function')throw fail('invalid_executor');
  if(success!==undefined&&typeof success!=='function')throw fail('invalid_success_predicate');
  const entitlement=entitlementFrom(envelope,licenseOptions);
  if(account.planId!==entitlement.plan.id)throw fail('plan_mismatch');
  if(feature!==undefined){
    if(typeof feature!=='string'||!ALL_FEATURES.has(feature))throw fail('invalid_feature');
    const granted=Object.hasOwn(entitlement.features,feature)?entitlement.features[feature]:false;
    if(granted!==true)throw fail('feature_not_entitled');
  }
  const spend=authorizeSpend({estimateUsd,spentTodayUsd,spentThisMonthUsd,policy:spendPolicy,approved});
  if(!spend.allowed){const error=fail('spend_limit_exceeded');error.breaches=spend.breaches;throw error;}
  const reservation=await account.reserve(taskId,{advanced});
  // Idempotency: an already committed or actively reserved task must never trigger a
  // second potentially billable provider call under the same task identifier.
  if(reservation.status==='already_committed'||reservation.status==='already_reserved'){
    return {status:reservation.status,taskId,plan:entitlement.plan.id,executed:false,reservation,spend};
  }
  let result;
  try{result=await execute({taskId,plan:entitlement.plan.id,entitlement,spend,reservation});}
  catch(error){try{await account.release(taskId);}catch{}throw error;}
  // A failed logical task must not consume the software usage allowance. Provider calls may
  // still have incurred external charges; that is reported separately, never hidden here.
  let ok=true;
  if(success){try{ok=success(result)===true;}catch(error){try{await account.release(taskId);}catch{}throw error;}}
  if(!ok){
    // The task already ran: a release failure (including usage_durability_failed) must still say so.
    let release;
    try{release=await account.release(taskId);}
    catch(error){if(error&&typeof error==='object'){error.executed=true;error.taskId=taskId;error.result=result;}throw error;}
    return {status:'released',taskId,plan:entitlement.plan.id,executed:true,result,reservation,spend,release};
  }
  // The task already executed: a commit failure must not discard its result or hide that it ran.
  let commit;
  try{commit=await account.commit(taskId);}
  catch(error){if(error&&typeof error==='object'){error.executed=true;error.taskId=taskId;error.result=result;}throw error;}
  return {status:'completed',taskId,plan:entitlement.plan.id,executed:true,result,reservation,spend,commit};
}
