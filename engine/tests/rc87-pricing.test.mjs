// RC87: versioned offline price catalog, freshness and token-category accounting.
import test from 'node:test';
import assert from 'node:assert/strict';
import {race,plan} from '../scripts/race.mjs';
import {validatePricingCatalog,validatePricingOptions,lookupPrice,categoryCost,costUsd} from '../scripts/pricing.mjs';
import {PROVIDER_IDS} from '../scripts/providers.mjs';
const NOW=Date.UTC(2026,11,17,12);const now=()=>NOW;
const env={OPENAI_API_KEY:'fixture-openai-secret',ANTHROPIC_API_KEY:'fixture-anthropic-secret',GEMINI_API_KEY:'fixture-gemini-secret',DEEPSEEK_API_KEY:'fixture-deepseek-secret'};
// Illustrative figures for tests only; not real provider prices.
const entry=(provider,model,rates,more={})=>({provider,model,currency:'USD',effectiveFrom:'2026-12-01',retrievedAt:'2026-12-10',source:{kind:'operator_entry',reference:'test fixture'},rates,...more});
const catalog=(entries)=>({schemaVersion:1,catalogVersion:'2026.12-test',entries});
const full={inputUsdPerMillion:2,outputUsdPerMillion:8,cachedInputUsdPerMillion:0.5,cacheWriteUsdPerMillion:2.5};
const req=(t,pricing,more={})=>({prompt:'Return 42',targets:t,allowCloud:true,maxTokens:100,pricing,...more});
const openaiReply=usage=>Response.json({choices:[{message:{content:'42'},finish_reason:'stop'}],usage});
test('catalog entries need provenance, a valid date, USD and no duplicates',()=>{
  assert.equal(validatePricingCatalog(catalog([entry('openai','m',full)]),PROVIDER_IDS).entries.length,1);
  for(const bad of [catalog([entry('openai','m',full,{currency:'EUR'})]),catalog([entry('nope','m',full)]),catalog([entry('openai','m',full,{retrievedAt:'2026-13-01'})]),catalog([entry('openai','m',{inputUsdPerMillion:1})]),catalog([entry('openai','m',{...full,reasoningUsdPerMillion:1})]),catalog([entry('openai','m',full,{source:{kind:'rumour'}})]),catalog([entry('openai','m',full),entry('openai','m',full)]),{...catalog([entry('openai','m',full)]),schemaVersion:2},catalog([])])
    assert.throws(()=>validatePricingCatalog(bad,PROVIDER_IDS),{code:'invalid_pricing_catalog'});
  assert.throws(()=>validatePricingOptions({catalog:catalog([entry('openai','m',full)]),onStale:'ignore'},PROVIDER_IDS),{code:'invalid_pricing'});
});
test('the entry in effect is chosen by date and freshness is classified',()=>{
  const p=validatePricingOptions({catalog:catalog([entry('openai','m',{inputUsdPerMillion:1,outputUsdPerMillion:1},{effectiveFrom:'2026-06-01',retrievedAt:'2026-06-01'}),entry('openai','m',full),entry('openai','m',full,{effectiveFrom:'2027-01-01',retrievedAt:'2026-12-10'})]),maxAgeDays:30},PROVIDER_IDS);
  const found=lookupPrice(p,'openai','m',NOW);assert.equal(found.status,'priced');assert.equal(found.entry.effectiveFrom,'2026-12-01');
  assert.equal(lookupPrice(p,'openai','m',Date.UTC(2027,0,20)).status,'stale');
  assert.equal(lookupPrice(p,'openai','other',NOW).status,'no_entry');
});
test('a stale price is refused by default and never used silently',()=>{
  const t=[{id:'a',provider:'openai',model:'m'}];
  const stale=catalog([entry('openai','m',full,{retrievedAt:'2026-10-01'})]);
  assert.throws(()=>plan(req(t,{catalog:stale}),env,{now}),{code:'pricing_stale',targetId:'a'});
  const unpriced=plan(req(t,{catalog:stale,onStale:'unpriced'}),env,{now});
  assert.equal(unpriced.plannedEstimatedUsd,null);assert.equal(unpriced.pricing.targets[0].status,'stale');
  assert.throws(()=>plan(req(t,{catalog:stale,onStale:'unpriced'},{estimatedBudgetUsd:1}),env,{now}),{code:'missing_price_estimate'});
  assert.throws(()=>plan(req(t,{catalog:stale},{rates:{a:{inputUsdPerMillion:1,outputUsdPerMillion:1}}}),env,{now}),{code:'ambiguous_pricing'});
  const fresh=plan(req(t,{catalog:catalog([entry('openai','m',full)])},{estimatedBudgetUsd:1}),env,{now});
  assert.equal(fresh.pricing.catalogVersion,'2026.12-test');assert.equal(fresh.pricing.targets[0].source.kind,'operator_entry');
  assert.ok(fresh.plannedEstimatedUsd>0);assert.match(fresh.pricing.disclaimer,/not an invoice/);
});
test('OpenAI-style cached and reasoning tokens are priced by category',async()=>{
  const t=[{id:'a',provider:'openai',model:'m'}];
  const usage={prompt_tokens:1000,completion_tokens:50,total_tokens:1050,prompt_tokens_details:{cached_tokens:800},completion_tokens_details:{reasoning_tokens:30}};
  const r=await race(req(t,{catalog:catalog([entry('openai','m',full)])}),{env,now,fetcher:async()=>openaiReply(usage)});
  const o=r.budget.observedByTarget[0];
  assert.deepEqual(o.categories,{uncachedInput:200,cachedInput:800,cacheWrite:0,output:50});assert.equal(o.reasoningTokens,30);
  // 200*2 + 800*0.5 + 50*8 = 1200 per million tokens.
  assert.equal(o.estimatedUsd,0.0012);assert.equal(r.budget.observedEstimatedUsd,0.0012);
  // Without a cached-input price the estimate is unknown, never zero or full price.
  const noCache=await race(req(t,{catalog:catalog([entry('openai','m',{inputUsdPerMillion:2,outputUsdPerMillion:8})])}),{env,now,fetcher:async()=>openaiReply(usage)});
  assert.equal(noCache.budget.observedEstimatedUsd,null);assert.deepEqual([noCache.budget.observedByTarget[0].reason,noCache.budget.observedByTarget[0].category],['unpriced_token_category','cachedInput']);
});
test('Anthropic cache reads and five-minute cache writes are priced; other classes are unsupported',async()=>{
  const t=[{id:'c',provider:'anthropic',model:'m'}];
  const reply=usage=>Response.json({role:'assistant',content:[{type:'text',text:'42'}],stop_reason:'end_turn',usage});
  const pricing={catalog:catalog([entry('anthropic','m',full)])};
  const r=await race(req(t,pricing),{env,now,fetcher:async()=>reply({input_tokens:100,output_tokens:10,cache_read_input_tokens:1000,cache_creation_input_tokens:200,cache_creation:{ephemeral_5m_input_tokens:200}})});
  assert.deepEqual(r.budget.observedByTarget[0].categories,{uncachedInput:100,cachedInput:1000,cacheWrite:200,output:10});
  // 100*2 + 1000*0.5 + 200*2.5 + 10*8 = 1280 per million.
  assert.equal(r.budget.observedEstimatedUsd,0.00128);
  const hour=await race(req(t,pricing),{env,now,fetcher:async()=>reply({input_tokens:100,output_tokens:10,cache_creation_input_tokens:200,cache_creation:{ephemeral_1h_input_tokens:200}})});
  assert.equal(hour.budget.observedEstimatedUsd,null);assert.equal(hour.budget.observedByTarget[0].reason,'usage_categories_unavailable');
  const tool=await race(req(t,pricing),{env,now,fetcher:async()=>reply({input_tokens:100,output_tokens:10,server_tool_use:{web_search_requests:1}})});
  assert.equal(tool.budget.observedEstimatedUsd,null);
});
test('Gemini cached content and thoughts are accounted; tool-use prompt tokens stay unknown',async()=>{
  const t=[{id:'g',provider:'gemini',model:'m'}];
  const reply=usageMetadata=>Response.json({candidates:[{content:{role:'model',parts:[{text:'42'}]},finishReason:'STOP'}],usageMetadata});
  const pricing={catalog:catalog([entry('gemini','m',full)])};
  const r=await race(req(t,pricing),{env,now,fetcher:async()=>reply({promptTokenCount:1000,cachedContentTokenCount:600,candidatesTokenCount:20,thoughtsTokenCount:30,totalTokenCount:1050})});
  assert.deepEqual(r.budget.observedByTarget[0].categories,{uncachedInput:400,cachedInput:600,cacheWrite:0,output:50});assert.equal(r.budget.observedByTarget[0].reasoningTokens,30);
  assert.equal(r.budget.observedEstimatedUsd,0.0015);
  const tool=await race(req(t,pricing),{env,now,fetcher:async()=>reply({promptTokenCount:10,candidatesTokenCount:2,toolUsePromptTokenCount:5,totalTokenCount:17})});
  assert.equal(tool.budget.observedEstimatedUsd,null);
});
test('a vendor cache field without the standard detail is not interpreted',async()=>{
  const t=[{id:'d',provider:'deepseek',model:'m'}];
  const r=await race(req(t,{catalog:catalog([entry('deepseek','m',full)])}),{env,now,fetcher:async()=>openaiReply({prompt_tokens:100,completion_tokens:5,prompt_cache_hit_tokens:80,prompt_cache_miss_tokens:20})});
  assert.equal(r.budget.observedEstimatedUsd,null);
});
test('failed and retried requests are never priced as free',async()=>{
  const t=[{id:'a',provider:'openai',model:'m'}];
  const r=await race(req(t,{catalog:catalog([entry('openai','m',full)])}),{env,now,fetcher:async()=>new Response('',{status:500})});
  assert.equal(r.budget.observedEstimatedUsd,null);assert.equal(r.budget.observedByTarget[0].reason,'failed_request_billing_unknown');
});
test('category arithmetic is exact decimal',()=>{
  assert.equal(costUsd(categoryCost({uncachedInput:3,cachedInput:0,cacheWrite:0,output:7},{inputUsdPerMillion:0.1,outputUsdPerMillion:0.2}).terms),0.0000017);
  assert.equal(categoryCost({audio:1},full).reason,'unsupported_token_category');
  assert.equal(categoryCost(null,full).reason,'usage_categories_unavailable');
});
