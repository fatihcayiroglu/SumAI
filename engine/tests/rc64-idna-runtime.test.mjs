import test from 'node:test';
import assert from 'node:assert/strict';
import {customEndpoint} from '../scripts/custom.mjs';
const envFor=host=>({SUMAI_CUSTOM_ENDPOINT:`https://${host}/v1/chat/completions`,SUMAI_CUSTOM_TRUSTED_HOST:host});
test('rejects a malformed ACE label even next to a valid one',()=>{
 for(const host of ['xn--bcher-kva.xn--a.com','xn--abc.xn--bcher-kva.de'])assert.throws(()=>customEndpoint(envFor(host)),{code:'invalid_custom_endpoint'});
});
test('accepts multiple valid canonical ACE labels',()=>{
 const env=envFor('xn--bcher-kva.xn--p1ai');assert.equal(customEndpoint(env),env.SUMAI_CUSTOM_ENDPOINT);
});
