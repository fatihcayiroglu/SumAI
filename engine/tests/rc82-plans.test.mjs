import test from 'node:test';
import assert from 'node:assert/strict';
import {PLAN_IDS,PLANS,FOUNDER_LIFETIME_LIMIT,getPlan,isProPlan,featureMatrix,monthWindow} from '../scripts/plans.mjs';

test('plan catalog matches approved commercial pricing',()=>{
  assert.deepEqual([...PLAN_IDS],['free','pro_monthly','pro_annual','founder_lifetime']);
  assert.equal(PLANS.free.priceUsd,0);
  assert.equal(PLANS.pro_monthly.priceUsd,9.99);
  assert.equal(PLANS.pro_annual.priceUsd,79.99);
  assert.equal(PLANS.founder_lifetime.priceUsd,129.99);
  assert.equal(PLANS.founder_lifetime.billing,'one_time');
  assert.equal(PLANS.pro_monthly.billing,'monthly');
  assert.equal(PLANS.pro_annual.billing,'annual');
});

test('free plan enforces 100 total and 20 advanced tasks per month',()=>{
  assert.equal(PLANS.free.totalTasksPerMonth,100);
  assert.equal(PLANS.free.advancedTasksPerMonth,20);
  for(const id of ['pro_monthly','pro_annual','founder_lifetime']){
    assert.equal(PLANS[id].totalTasksPerMonth,null);
    assert.equal(PLANS[id].advancedTasksPerMonth,null);
  }
});

test('founder lifetime is limited to 500 licenses and shares Pro features',()=>{
  assert.equal(FOUNDER_LIFETIME_LIMIT,500);
  assert.equal(PLANS.founder_lifetime.limit,500);
  for(const id of ['pro_monthly','pro_annual','founder_lifetime']){
    assert.deepEqual(featureMatrix(id).features,featureMatrix('pro_annual').features);
    assert.equal(isProPlan(id),true);
  }
  assert.equal(isProPlan('free'),false);
});

test('security features are present on the free plan and Pro is a strict superset',()=>{
  const free=featureMatrix('free').features;
  for(const key of ['securityProtections','apiKeyProtection','spendingControls','parallelRacing','aiJudging','responseSynthesis','multipleProviders','byok','localModels','hybridOrchestration']){
    assert.equal(free[key],true,key);
  }
  const pro=featureMatrix('pro_monthly').features;
  for(const key of Object.keys(free))assert.equal(pro[key],true,key);
  for(const key of ['unlimitedTasks','advancedParallelRacing','unlimitedJudging','customJudgeRubrics','advancedRouting','detailedAnalytics','analyticsExport']){
    assert.equal(free[key],undefined,key);
    assert.equal(pro[key],true,key);
  }
});

test('invalid plan identifiers are rejected without prototype lookup',()=>{
  for(const bad of ['', 'nope','__proto__','constructor','toString',null,undefined,42,{},[]]){
    assert.throws(()=>getPlan(bad),{code:'invalid_plan'});
    assert.throws(()=>isProPlan(bad),{code:'invalid_plan'});
  }
});

test('monthWindow computes consistent UTC month boundaries',()=>{
  const jan=monthWindow(Date.UTC(2026,0,15,12,30));
  assert.deepEqual(jan,{key:'2026-01',startMs:Date.UTC(2026,0,1),endMs:Date.UTC(2026,1,1)});
  const decEnd=monthWindow(Date.UTC(2026,11,31,23,59,59,999));
  assert.equal(decEnd.key,'2026-12');
  assert.equal(decEnd.endMs,Date.UTC(2027,0,1));
  const start=monthWindow(Date.UTC(2026,2,1,0,0,0));
  assert.equal(start.key,'2026-03');
  assert.equal(start.startMs,Date.UTC(2026,2,1));
  assert.equal(start.endMs-Date.UTC(2026,2,1),31*24*60*60*1000);
});

test('monthWindow rejects non-integer or negative time',()=>{
  for(const bad of [-1,1.5,NaN,Infinity,'2026-01-01',null,Number.MAX_SAFE_INTEGER+2]){
    assert.throws(()=>monthWindow(bad),{code:'invalid_time'});
  }
  assert.equal(monthWindow(0).key,'1970-01');
});

