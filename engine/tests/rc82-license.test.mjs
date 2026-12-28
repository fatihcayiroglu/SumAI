import test from 'node:test';
import assert from 'node:assert/strict';
import {generateKeyPairSync} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {signEntitlement,verifyEntitlement,publicKeyFromPrivate,ENTITLEMENT_ALG} from '../scripts/license.mjs';

const {privateKey:keyA,publicKey:pubA}=generateKeyPairSync('ed25519');
const {privateKey:keyB,publicKey:pubB}=generateKeyPairSync('ed25519');
const now=Date.UTC(2026,5,15);
const day=24*60*60*1000;
const basePayload=(over={})=>({schemaVersion:1,licenseId:'lic_12345',plan:'pro_monthly',issuedAt:now-100*day,expiresAt:now+30*day,keyId:'k1',deviceId:null,...over});
const pubKeys={k1:pubA,k2:pubB};
const sign=(over={},key=keyA,keyId='k1')=>signEntitlement(basePayload(over),key,keyId);

test('valid Ed25519 entitlement verifies and exposes plan features',()=>{
  const env=sign();
  assert.equal(env.alg,ENTITLEMENT_ALG);
  const r=verifyEntitlement(env,{publicKeys:pubKeys,nowMs:now});
  assert.equal(r.valid,true);
  assert.equal(r.status,'active');
  assert.equal(r.plan.id,'pro_monthly');
  assert.equal(r.features.unlimitedTasks,true);
  assert.equal(r.licenseId,'lic_12345');
});

test('tampered payload or signature is rejected',()=>{
  const env=sign();
  const payload=JSON.parse(Buffer.from(env.payload,'base64url').toString('utf8'));
  payload.licenseId='lic_tampered';
  const tampered={...env,payload:Buffer.from(JSON.stringify(payload)).toString('base64url')};
  const r=verifyEntitlement(tampered,{publicKeys:pubKeys,nowMs:now});
  assert.equal(r.valid,false);
  assert.equal(r.reason,'bad_signature');
  const badSig={...env,signature:'A'.repeat(86)};
  assert.equal(verifyEntitlement(badSig,{publicKeys:pubKeys,nowMs:now}).reason,'bad_signature');
});

test('key rotation uses envelope keyId and isolates unknown keys',()=>{
  const oldEnv=sign({licenseId:'lic_old'},keyA,'k1');
  const newEnv=signEntitlement(basePayload({licenseId:'lic_new',keyId:'k2'}),keyB,'k2');
  assert.equal(verifyEntitlement(oldEnv,{publicKeys:pubKeys,nowMs:now}).valid,true);
  assert.equal(verifyEntitlement(newEnv,{publicKeys:pubKeys,nowMs:now}).valid,true);
  assert.equal(verifyEntitlement(newEnv,{publicKeys:{k1:pubA},nowMs:now}).reason,'unknown_key');
  const mismatch={...newEnv,keyId:'k1'};
  assert.equal(verifyEntitlement(mismatch,{publicKeys:pubKeys,nowMs:now}).reason,'key_id_mismatch');
});

test('expiry honors offline grace period',()=>{
  const env=sign({expiresAt:now-1000});
  const active=verifyEntitlement(env,{publicKeys:pubKeys,nowMs:now-2000});
  assert.equal(active.valid,true);
  assert.equal(active.status,'active');
  const grace=verifyEntitlement(env,{publicKeys:pubKeys,nowMs:now+5*day,graceMs:7*day});
  assert.equal(grace.valid,true);
  assert.equal(grace.status,'grace');
  assert.equal(grace.graceUntilMs,now-1000+7*day);
  const expired=verifyEntitlement(env,{publicKeys:pubKeys,nowMs:now+9*day,graceMs:7*day});
  assert.equal(expired.valid,false);
  assert.equal(expired.status,'expired');
  assert.equal(expired.reason,'expired');
  assert.equal(verifyEntitlement(env,{publicKeys:pubKeys,nowMs:now+9*day,graceMs:0}).valid,false);
});

test('founder lifetime requires null expiry while subscriptions require finite expiry',()=>{
  const life=sign({plan:'founder_lifetime',expiresAt:null});
  const r=verifyEntitlement(life,{publicKeys:pubKeys,nowMs:now+3650*day});
  assert.equal(r.valid,true);
  assert.equal(r.plan.billing,'one_time');
  assert.equal(r.expiresAt,null);
  assert.throws(()=>signEntitlement(basePayload({plan:'pro_monthly',expiresAt:null}),keyA,'k1'),{code:'invalid_expiry'});
  assert.throws(()=>signEntitlement(basePayload({plan:'founder_lifetime',expiresAt:now+day}),keyA,'k1'),{code:'invalid_expiry'});
});

test('device binding requires matching privacy-preserving device id',()=>{
  const bound=sign({deviceId:'device-abc12345'});
  assert.equal(verifyEntitlement(bound,{publicKeys:pubKeys,nowMs:now,deviceId:'device-abc12345'}).valid,true);
  assert.equal(verifyEntitlement(bound,{publicKeys:pubKeys,nowMs:now,deviceId:'device-other999'}).reason,'device_mismatch');
  assert.equal(verifyEntitlement(bound,{publicKeys:pubKeys,nowMs:now}).reason,'device_mismatch');
  assert.equal(verifyEntitlement(sign(),{publicKeys:pubKeys,nowMs:now}).valid,true);
});

test('revocation supports list, set and callback',()=>{
  const env=sign();
  assert.equal(verifyEntitlement(env,{publicKeys:pubKeys,nowMs:now,revoked:['lic_12345']}).reason,'revoked');
  assert.equal(verifyEntitlement(env,{publicKeys:pubKeys,nowMs:now,revoked:new Set(['lic_12345'])}).reason,'revoked');
  assert.equal(verifyEntitlement(env,{publicKeys:pubKeys,nowMs:now,revoked:id=>id==='lic_12345'}).reason,'revoked');
  assert.equal(verifyEntitlement(env,{publicKeys:pubKeys,nowMs:now,revoked:id=>id==='other'}).valid,true);
  assert.equal(verifyEntitlement(env,{publicKeys:pubKeys,nowMs:now,revoked:()=>{throw new Error('boom');}}).reason,'revoked');
});

test('malformed, hostile and unexpected inputs fail closed without running getters',()=>{
  const env=sign();
  for(const bad of [null,undefined,'x',[],{...env,alg:'none'},{...env,schemaVersion:2},{...env,payload:'!!!'},{...env,payload:''}]){
    const r=verifyEntitlement(bad,{publicKeys:pubKeys,nowMs:now});
    assert.equal(r.valid,false);
  }
  let touched=0;
  const hostile={};
  for(const k of ['schemaVersion','alg','keyId','payload','signature'])Object.defineProperty(hostile,k,{get(){touched++;return env[k];},enumerable:true});
  assert.equal(verifyEntitlement(hostile,{publicKeys:pubKeys,nowMs:now}).reason,'malformed_envelope');
  assert.equal(touched,0);
  const protoHostile=Object.create({publicKeys:{k1:pubA},nowMs:now});
  assert.equal(verifyEntitlement(env,protoHostile).reason,'invalid_options');
  const inherited=Object.create({plan:'founder_lifetime'});
  Object.assign(inherited,JSON.parse(Buffer.from(env.payload,'base64url').toString('utf8')));
  const dup=Buffer.from('{"schemaVersion":1,"plan":"free","plan":"founder_lifetime"}').toString('base64url');
  assert.equal(verifyEntitlement({...env,payload:dup},{publicKeys:pubKeys,nowMs:now}).reason,'malformed_payload');
});

test('signing validates payloads and module ships no private key material',()=>{
  assert.throws(()=>signEntitlement(basePayload({plan:'enterprise'}),keyA,'k1'),{code:'invalid_plan'});
  assert.throws(()=>signEntitlement(basePayload({expiresAt:now-200*day}),keyA,'k1'),{code:'invalid_expiry'});
  assert.throws(()=>signEntitlement(basePayload(),pubA,'k1'),/invalid_private_key/);
  assert.equal(publicKeyFromPrivate(keyA).asymmetricKeyType,'ed25519');
  const source=readFileSync(new URL('../scripts/license.mjs',import.meta.url),'utf8');
  assert.equal(/-----BEGIN [A-Z ]*PRIVATE KEY-----/.test(source),false);
});


