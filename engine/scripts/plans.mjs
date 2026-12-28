// Central commercial plan catalog. All prices and limits live here only.
export const PLAN_IDS=Object.freeze(['free','pro_monthly','pro_annual','founder_lifetime']);

const freeFeatures=Object.freeze({
  multipleProviders:true, byok:true, localModels:true, agensi:true, hybridOrchestration:true,
  automaticModelSelection:true, basicRouting:true, automaticFallback:true, basicAnalytics:true,
  parallelRacing:true, aiJudging:true, responseSynthesis:true,
  securityProtections:true, apiKeyProtection:true, spendingControls:true, basicAgentIntegrations:true
});
const proOnlyFeatures=Object.freeze({
  unlimitedTasks:true, advancedParallelRacing:true, unlimitedJudging:true, unlimitedSynthesis:true,
  customJudgeRubrics:true, multiStageVerification:true, advancedRouting:true, advancedAutomation:true,
  advancedOrchestrationProfiles:true, projectConfigurations:true, detailedAnalytics:true,
  analyticsExport:true, advancedAgentTemplates:true
});
const proFeatures=Object.freeze({...freeFeatures,...proOnlyFeatures});

export const PLANS=Object.freeze({
  free: Object.freeze({id:'free',label:'SumAI Free',priceUsd:0,billing:'free',totalTasksPerMonth:100,advancedTasksPerMonth:20,features:freeFeatures}),
  pro_monthly: Object.freeze({id:'pro_monthly',label:'SumAI Pro Monthly',priceUsd:9.99,billing:'monthly',totalTasksPerMonth:null,advancedTasksPerMonth:null,features:proFeatures}),
  pro_annual: Object.freeze({id:'pro_annual',label:'SumAI Pro Annual',priceUsd:79.99,billing:'annual',totalTasksPerMonth:null,advancedTasksPerMonth:null,features:proFeatures}),
  founder_lifetime: Object.freeze({id:'founder_lifetime',label:'SumAI Founder Lifetime',priceUsd:129.99,billing:'one_time',limit:500,totalTasksPerMonth:null,advancedTasksPerMonth:null,features:proFeatures})
});

export const FOUNDER_LIFETIME_LIMIT=500;

export function getPlan(planId){
  if(typeof planId!=='string'||!Object.hasOwn(PLANS,planId))throw Object.assign(new Error('invalid_plan'),{code:'invalid_plan'});
  return PLANS[planId];
}
export function isProPlan(planId){return getPlan(planId).billing!=='free';}
export function featureMatrix(planId){const plan=getPlan(planId);return Object.freeze({plan:plan.id,features:{...plan.features}});}
export function monthWindow(nowMs=Date.now()){
  if(!Number.isSafeInteger(nowMs)||nowMs<0)throw Object.assign(new Error('invalid_time'),{code:'invalid_time'});
  const d=new Date(nowMs),y=d.getUTCFullYear(),m=d.getUTCMonth();
  const startMs=Date.UTC(y,m,1),endMs=Date.UTC(y,m+1,1);
  const key=String(y)+'-'+String(m+1).padStart(2,'0');
  return {key,startMs,endMs};
}
