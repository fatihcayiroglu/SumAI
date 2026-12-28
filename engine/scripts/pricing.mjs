// Versioned provider pricing metadata (RC87). Pure: no I/O, no network, no clock of its own.
//
// A catalog is an operator-maintained, offline document. SumAI never downloads prices, so
// there is no online source to fall back from: the catalog in hand is the only source, and
// each entry carries where its figures came from and when they were checked. Entries older
// than the freshness window are either refused or treated as unpriced, never used silently.
//
// Costs computed here are estimates from provider-reported token counts and the catalog.
// They are not invoices: providers round, discount, bill failed or partial requests, and may
// bill categories a response does not report. A token category with a nonzero count and no
// catalog price makes the whole observed estimate unknown (null), never zero.
//
// Token categories:
// - uncachedInput: input tokens billed at the normal input rate.
// - cachedInput:   input tokens served from a provider prompt cache (cache read / cache hit).
// - cacheWrite:    input tokens written to a provider prompt cache (5-minute class only).
// - output:        generated tokens, including reasoning or thinking tokens, which the
//                  supported providers bill at the output rate; reasoning is reported as an
//                  informational subset of output, not as an extra charge.
import {sumCosts} from './estimate.mjs';
const fail=code=>Object.assign(new Error(code),{code});
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const exactKeys=(x,allowed)=>object(x)&&Object.keys(x).every(k=>allowed.includes(k));
const int=(n,min,max)=>Number.isSafeInteger(n)&&n>=min&&n<=max;
const price=x=>typeof x==='number'&&Number.isFinite(x)&&x>=0&&x<=100000;
const text=(x,max)=>typeof x==='string'&&x.trim().length>0&&x.length<=max&&!/[\x00-\x1f]/.test(x);
const DAY=86400000;
const SOURCES=['provider_price_page','contract','invoice','operator_entry'];
const RATE_KEYS=['inputUsdPerMillion','outputUsdPerMillion','cachedInputUsdPerMillion','cacheWriteUsdPerMillion'];
export const CATEGORY_RATES=Object.freeze({uncachedInput:'inputUsdPerMillion',cachedInput:'cachedInputUsdPerMillion',cacheWrite:'cacheWriteUsdPerMillion',output:'outputUsdPerMillion'});
export const PRICING_DISCLAIMER='Estimates from an operator-maintained offline price catalog and provider-reported token counts; not an invoice or a provider-enforced cap. Failed, partial and retried requests may be billed.';
function day(value){
  if(typeof value!=='string'||!/^\d{4}-\d{2}-\d{2}$/.test(value))return null;
  const t=Date.parse(value+'T00:00:00Z');
  return Number.isFinite(t)&&new Date(t).toISOString().slice(0,10)===value?t:null;
}
const modelId=x=>typeof x==='string'&&/^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$/.test(x)&&!x.includes('..');
export function validatePricingCatalog(raw,providerIds){
  if(!exactKeys(raw,['schemaVersion','catalogVersion','entries'])||raw.schemaVersion!==1||!text(raw.catalogVersion,64)||!/^[A-Za-z0-9._-]+$/.test(raw.catalogVersion))throw fail('invalid_pricing_catalog');
  if(!Array.isArray(raw.entries)||raw.entries.length<1||raw.entries.length>500)throw fail('invalid_pricing_catalog');
  const seen=new Set(),entries=[];
  for(const e of raw.entries){
    if(!exactKeys(e,['provider','model','currency','effectiveFrom','retrievedAt','source','rates'])||['provider','model','currency','effectiveFrom','retrievedAt','source','rates'].some(k=>!Object.hasOwn(e,k)))throw fail('invalid_pricing_catalog');
    if(!providerIds.includes(e.provider)||!modelId(e.model)||e.currency!=='USD')throw fail('invalid_pricing_catalog');
    const from=day(e.effectiveFrom),retrieved=day(e.retrievedAt);
    if(from===null||retrieved===null)throw fail('invalid_pricing_catalog');
    if(!exactKeys(e.source,['kind','reference'])||!SOURCES.includes(e.source.kind)||(e.source.reference!==undefined&&!text(e.source.reference,300)))throw fail('invalid_pricing_catalog');
    if(!exactKeys(e.rates,RATE_KEYS)||!price(e.rates.inputUsdPerMillion)||!price(e.rates.outputUsdPerMillion))throw fail('invalid_pricing_catalog');
    for(const k of ['cachedInputUsdPerMillion','cacheWriteUsdPerMillion'])if(e.rates[k]!==undefined&&!price(e.rates[k]))throw fail('invalid_pricing_catalog');
    // Several effective dates per model are allowed; the same model and date twice is ambiguous.
    const key=JSON.stringify([e.provider,e.model,e.effectiveFrom]);
    if(seen.has(key))throw fail('invalid_pricing_catalog');seen.add(key);
    entries.push(Object.freeze({provider:e.provider,model:e.model,currency:'USD',effectiveFrom:e.effectiveFrom,retrievedAt:e.retrievedAt,source:Object.freeze({...e.source}),rates:Object.freeze(Object.fromEntries(RATE_KEYS.filter(k=>e.rates[k]!==undefined).map(k=>[k,e.rates[k]])))}));
  }
  return Object.freeze({schemaVersion:1,catalogVersion:raw.catalogVersion,entries:Object.freeze(entries)});
}
export function validatePricingOptions(raw,providerIds){
  if(raw===undefined)return undefined;
  if(!exactKeys(raw,['catalog','maxAgeDays','onStale'])||!Object.hasOwn(raw,'catalog'))throw fail('invalid_pricing');
  const maxAgeDays=raw.maxAgeDays??30,onStale=raw.onStale??'refuse';
  if(!int(maxAgeDays,1,365)||!['refuse','unpriced'].includes(onStale))throw fail('invalid_pricing');
  return Object.freeze({catalog:validatePricingCatalog(raw.catalog,providerIds),maxAgeDays,onStale});
}
// Select the entry in effect today for one provider/model and classify its freshness.
export function lookupPrice(pricing,provider,model,nowMs){
  if(!Number.isSafeInteger(nowMs)||nowMs<0)throw fail('invalid_time');
  const candidates=pricing.catalog.entries.filter(e=>e.provider===provider&&e.model===model&&day(e.effectiveFrom)<=nowMs).sort((a,b)=>day(b.effectiveFrom)-day(a.effectiveFrom));
  const entry=candidates[0];
  if(!entry)return {status:'no_entry',entry:null};
  const age=nowMs-day(entry.retrievedAt);
  if(age<0)return {status:'invalid_future_retrieval',entry};
  if(age>pricing.maxAgeDays*DAY)return {status:'stale',entry};
  return {status:'priced',entry};
}
function terms(count,rate){
  const [coefficient,exp='0']=String(rate).split('e');const [a,b='']=coefficient.split('.');
  return {n:BigInt(a+b)*BigInt(count),scale:Number(exp)-b.length-6};
}
// Price token categories with one catalog entry. Returns exact decimal terms or an explained null.
export function categoryCost(categories,rates){
  if(!object(categories))return {terms:null,reason:'usage_categories_unavailable'};
  const out=[];
  for(const [category,count] of Object.entries(categories)){
    if(!Object.hasOwn(CATEGORY_RATES,category)||!Number.isSafeInteger(count)||count<0)return {terms:null,reason:'unsupported_token_category',category};
    if(count===0)continue;
    const rate=rates[CATEGORY_RATES[category]];
    if(rate===undefined)return {terms:null,reason:'unpriced_token_category',category};
    out.push(terms(count,rate));
  }
  return {terms:out,reason:null};
}
export function costUsd(t){return t===null?null:sumCosts(t).value;}
