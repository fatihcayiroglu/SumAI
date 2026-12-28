// Spending authorization boundary: estimate-first budget policy for task, daily and monthly caps.
// Never authorizes a paid request that exceeds an explicit limit without an explicit approval token.
const fail=code=>Object.assign(new Error(code),{code});
const SAFE_USD=v=>typeof v==='number'&&Number.isFinite(v)&&v>=0;
export function validateSpendPolicy(policy){
  if(policy===null||typeof policy!=='object'||Array.isArray(policy))throw fail('invalid_spend_policy');
  const keys=Reflect.ownKeys(policy);
  const allowed=['perTaskLimitUsd','dailyLimitUsd','monthlyLimitUsd'];
  for(const k of keys){if(typeof k!=='string'||!allowed.includes(k))throw fail('invalid_spend_policy');const d=Object.getOwnPropertyDescriptor(policy,k);if(!d||!Object.hasOwn(d,'value')||d.get||d.set||(d.value!==null&&!SAFE_USD(d.value)))throw fail('invalid_spend_policy');}
  // Own data properties only: inherited or polluted prototype values must never become limits.
  const own=k=>{const d=Object.getOwnPropertyDescriptor(policy,k);return d?d.value:null;};
  return Object.freeze({perTaskLimitUsd:own('perTaskLimitUsd'),dailyLimitUsd:own('dailyLimitUsd'),monthlyLimitUsd:own('monthlyLimitUsd')});
}
export function authorizeSpend({estimateUsd,spentTodayUsd=0,spentThisMonthUsd=0,policy={},approved=false}={}){
  if(!SAFE_USD(estimateUsd))throw fail('invalid_spend_estimate');
  if(!SAFE_USD(spentTodayUsd)||!SAFE_USD(spentThisMonthUsd))throw fail('invalid_spend_totals');
  if(typeof approved!=='boolean')throw fail('invalid_spend_approval');
  const limits=validateSpendPolicy(policy);
  const check=(limit,spent)=>{
    if(limit===null)return null;
    const projected=spent+estimateUsd;
    return projected>limit?{limit,spent,projected,exceededBy:projected-limit}:null;
  };
  const breaches=[];
  const task=limits.perTaskLimitUsd===null?null:(estimateUsd>limits.perTaskLimitUsd?{limit:limits.perTaskLimitUsd,projected:estimateUsd,exceededBy:estimateUsd-limits.perTaskLimitUsd}:null);
  if(task)breaches.push({scope:'task',...task});
  const daily=check(limits.dailyLimitUsd,spentTodayUsd);if(daily)breaches.push({scope:'daily',...daily});
  const monthly=check(limits.monthlyLimitUsd,spentThisMonthUsd);if(monthly)breaches.push({scope:'monthly',...monthly});
  if(breaches.length===0)return Object.freeze({allowed:true,reason:'within_limits',estimateUsd,breaches:Object.freeze([])});
  if(approved)return Object.freeze({allowed:true,reason:'explicit_approval',estimateUsd,breaches:Object.freeze(breaches.map(b=>Object.freeze({...b}))),approval:true});
  return Object.freeze({allowed:false,reason:'spend_limit_exceeded',estimateUsd,breaches:Object.freeze(breaches.map(b=>Object.freeze({...b})))});
}
export function reconcileEstimate({estimatedUsd,actualUsd,providerReported=false,thresholdRatio=0.2}={}){
  if(!SAFE_USD(estimatedUsd)||!SAFE_USD(actualUsd))throw fail('invalid_spend_estimate');
  if(typeof providerReported!=='boolean')throw fail('invalid_spend_estimate');
  if(typeof thresholdRatio!=='number'||!Number.isFinite(thresholdRatio)||thresholdRatio<0||thresholdRatio>10)throw fail('invalid_spend_estimate');
  const delta=actualUsd-estimatedUsd;
  const varianceRatio=estimatedUsd===0?(actualUsd===0?0:null):delta/estimatedUsd;
  return Object.freeze({estimatedUsd,actualUsd,delta,varianceRatio,providerReported,unexpected:!providerReported||varianceRatio===null||Math.abs(varianceRatio)>thresholdRatio});
}
