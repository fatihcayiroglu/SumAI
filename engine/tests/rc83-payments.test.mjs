import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {WEBHOOK_EVENT_TYPES,verifyWebhookSignature,signWebhookPayload,createMemoryEventStore,processWebhookEvent,claimFounderEntitlement,createPaymentGateway} from '../scripts/payments.mjs';

const secret='whsec_test_only_0123456789abcdef';
const now=Date.UTC(2026,6,1);
const body=(event)=>JSON.stringify(event);
const grantEvent={id:'evt_1',type:'checkout.completed',data:{licenseId:'lic_1',plan:'pro_monthly',expiresAt:now+30*86400000}};
const signed=(event,ts=Math.floor(now/1000),sec=secret)=>signWebhookPayload(body(event),ts,sec);

test('webhook signature verification accepts valid signatures and rejects tampering',()=>{
  const raw=body(grantEvent);
  const header=signed(grantEvent);
  assert.equal(verifyWebhookSignature(raw,header,secret,{nowMs:now}),true);
  assert.throws(()=>verifyWebhookSignature(raw+'\n',header,secret,{nowMs:now}),{code:'invalid_webhook_signature'});
  assert.throws(()=>verifyWebhookSignature(raw,header,'another_secret_0123456789',{nowMs:now}),{code:'invalid_webhook_signature'});
  assert.throws(()=>verifyWebhookSignature(raw,'v1='+'a'.repeat(64),secret,{nowMs:now}),{code:'invalid_webhook_signature'});
  assert.throws(()=>verifyWebhookSignature(raw,'t=1,v1='+'a'.repeat(64),secret,{nowMs:now}),{code:'stale_webhook'});
  assert.throws(()=>verifyWebhookSignature(raw,header,'short',{nowMs:now}),{code:'invalid_webhook_signature'});
});

test('valid checkout, renewal, cancellation, refund and chargeback map to entitlement actions',()=>{
  const cases=[
    [grantEvent,{action:'grant',plan:'pro_monthly'}],
    [{id:'evt_2',type:'subscription.renewed',data:{licenseId:'lic_1',plan:'pro_annual',expiresAt:now+365*86400000}},{action:'grant',plan:'pro_annual'}],
    [{id:'evt_3',type:'subscription.cancelled',data:{licenseId:'lic_1',expiresAt:now+1000}},{action:'revoke_at_period_end'}],
    [{id:'evt_4',type:'payment.refunded',data:{licenseId:'lic_1'}},{action:'revoke',refund:true}],
    [{id:'evt_5',type:'payment.chargeback',data:{licenseId:'lic_1'}},{action:'revoke',chargeback:true}]
  ];
  for(const [event,expected] of cases){
    const store=createMemoryEventStore();
    const r=processWebhookEvent({rawBody:body(event),signatureHeader:signed(event),secret,store,nowMs:now});
    assert.equal(r.status,'processed');
    for(const [k,v] of Object.entries(expected))assert.equal(r[k],v,event.type+':'+k);
  }
  assert.equal(WEBHOOK_EVENT_TYPES.length,5);
});

test('replayed events are deduplicated by event id',()=>{
  const store=createMemoryEventStore();
  const first=processWebhookEvent({rawBody:body(grantEvent),signatureHeader:signed(grantEvent),secret,store,nowMs:now});
  assert.equal(first.status,'processed');
  const second=processWebhookEvent({rawBody:body(grantEvent),signatureHeader:signed(grantEvent),secret,store,nowMs:now});
  assert.equal(second.status,'duplicate');
  assert.equal(store.has('evt_1'),true);
});

test('malformed, unknown and unexpected events fail closed',()=>{
  const store=createMemoryEventStore();
  const bad=[{id:'evt_x',type:'unknown.event',data:{licenseId:'lic_1'}},{id:'evt_x',type:'checkout.completed',data:{licenseId:'lic_1',plan:'enterprise',expiresAt:now}},{id:'',type:'payment.refunded',data:{licenseId:'lic_1'}},{id:'evt_x',type:'payment.refunded',data:{licenseId:'lic_1',extra:true}},{id:'evt_x',type:'payment.refunded',data:{}}];
  for(const event of bad){
    assert.throws(()=>processWebhookEvent({rawBody:body(event),signatureHeader:signed(event),secret,store,nowMs:now}),/webhook_event/);
  }
  assert.throws(()=>processWebhookEvent({rawBody:'{bad',signatureHeader:signWebhookPayload('{bad',Math.floor(now/1000),secret),secret,store,nowMs:now}),{code:'invalid_webhook_event'});
  assert.equal(store.has('evt_x'),false);
});

test('founder lifetime slots are claimed from an authoritative backend, never a local counter',async()=>{
  let used=0;
  const backend={async claimFounderSlot({limit}){assert.equal(limit,500);if(used>=limit)return {granted:false,reason:'sold_out',slot:null};used++;return {granted:true,slot:used};}};
  const first=await claimFounderEntitlement(backend,{customerId:'cust_1'});
  assert.deepEqual(first,{granted:true,slot:1,plan:'founder_lifetime',limit:500});
  used=500;
  const soldOut=await claimFounderEntitlement(backend,{customerId:'cust_501'});
  assert.equal(soldOut.granted,false);
  assert.equal(soldOut.reason,'sold_out');
  await assert.rejects(claimFounderEntitlement({}, {customerId:'cust_1'}),{code:'founder_backend_required'});
  await assert.rejects(claimFounderEntitlement({claimFounderSlot:async()=>({granted:true,slot:501})},{customerId:'c'}),{code:'invalid_founder_response'});
  const source=readFileSync(new URL('../scripts/payments.mjs',import.meta.url),'utf8');
  assert.equal(/soldOut|localCounter|founderCount\s*=/.test(source),false);
});

test('gateway refuses live adapters and unsupported providers',async()=>{
  const adapter={testMode:true,async createCheckout({plan}){return {id:'cs_test_1',url:'https://sandbox.invalid/checkout/'+plan};}};
  const gateway=createPaymentGateway({provider:'mock',adapter,webhookSecret:secret,store:createMemoryEventStore()});
  const session=await gateway.createCheckout({plan:'pro_monthly'});
  assert.equal(session.id,'cs_test_1');
  const r=gateway.handleWebhook({rawBody:body(grantEvent),signatureHeader:signed(grantEvent),nowMs:now});
  assert.equal(r.status,'processed');
  const live=createPaymentGateway({provider:'mock',adapter:{...adapter,testMode:false},webhookSecret:secret,store:createMemoryEventStore()});
  await assert.rejects(live.createCheckout({plan:'pro_monthly'}),{code:'live_payment_not_authorized'});
  assert.throws(()=>createPaymentGateway({provider:'mock',adapter:null,webhookSecret:secret,store:createMemoryEventStore()}),{code:'payment_adapter_unavailable'});
});

