import test from 'node:test';
import assert from 'node:assert/strict';
import {authorizeSpend,reconcileEstimate,validateSpendPolicy} from '../scripts/cost-policy.mjs';

test('spend within all limits is allowed',()=>{
  const r=authorizeSpend({estimateUsd:0.2,spentTodayUsd:2,spentThisMonthUsd:10,policy:{perTaskLimitUsd:1,dailyLimitUsd:5,monthlyLimitUsd:50}});
  assert.equal(r.allowed,true);
  assert.equal(r.reason,'within_limits');
});

test('per-task, daily and monthly limits block unapproved spend',()=>{
  const task=authorizeSpend({estimateUsd:1.5,policy:{perTaskLimitUsd:1}});
  assert.equal(task.allowed,false);
  assert.equal(task.breaches[0].scope,'task');
  const daily=authorizeSpend({estimateUsd:1,spentTodayUsd:4.5,policy:{dailyLimitUsd:5}});
  assert.equal(daily.allowed,false);
  assert.equal(daily.breaches[0].scope,'daily');
  const monthly=authorizeSpend({estimateUsd:1,spentThisMonthUsd:50,policy:{monthlyLimitUsd:50}});
  assert.equal(monthly.allowed,false);
  assert.equal(monthly.breaches[0].scope,'monthly');
});

test('explicit approval allows exceeding limits but records breaches',()=>{
  const r=authorizeSpend({estimateUsd:3,spentTodayUsd:4,policy:{perTaskLimitUsd:1,dailyLimitUsd:5},approved:true});
  assert.equal(r.allowed,true);
  assert.equal(r.reason,'explicit_approval');
  assert.equal(r.approval,true);
  assert.equal(r.breaches.length,2);
});

test('policy validation rejects accessors, inherited and invalid values',()=>{
  assert.throws(()=>validateSpendPolicy({dailyLimitUsd:-1}),{code:'invalid_spend_policy'});
  assert.throws(()=>validateSpendPolicy({dailyLimitUsd:Infinity}),{code:'invalid_spend_policy'});
  assert.throws(()=>validateSpendPolicy({dailyLimitUsd:'5'}),{code:'invalid_spend_policy'});
  assert.throws(()=>validateSpendPolicy({unknown:1}),{code:'invalid_spend_policy'});
  let touched=0;
  const p={};Object.defineProperty(p,'dailyLimitUsd',{enumerable:true,get(){touched++;return 5;}});
  assert.throws(()=>validateSpendPolicy(p),{code:'invalid_spend_policy'});
  assert.equal(touched,0);
  assert.throws(()=>authorizeSpend({estimateUsd:null}),{code:'invalid_spend_estimate'});
  assert.throws(()=>authorizeSpend({estimateUsd:1,approved:'yes'}),{code:'invalid_spend_approval'});
});

test('estimate reconciliation flags provider mismatches only when material',()=>{
  const ok=reconcileEstimate({estimatedUsd:1,actualUsd:1.05,providerReported:true});
  assert.equal(ok.unexpected,false);
  assert.ok(Math.abs(ok.delta-0.05)<1e-9);
  assert.equal(reconcileEstimate({estimatedUsd:1,actualUsd:2,providerReported:true}).unexpected,true);
  assert.equal(reconcileEstimate({estimatedUsd:1,actualUsd:1,providerReported:false}).unexpected,true);
  assert.equal(reconcileEstimate({estimatedUsd:0,actualUsd:0.01,providerReported:true}).unexpected,true);
  assert.equal(reconcileEstimate({estimatedUsd:0,actualUsd:0,providerReported:true}).unexpected,false);
  assert.throws(()=>reconcileEstimate({estimatedUsd:-1,actualUsd:0}),{code:'invalid_spend_estimate'});
});
