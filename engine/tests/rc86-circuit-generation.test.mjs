import test from 'node:test';
import assert from 'node:assert/strict';
import {halfOpenGate} from '../scripts/resilience.mjs';
function open(gate,provider='openai',n=2){const t=[];for(let i=0;i<n;i++)t.push(gate.allow(provider).ticket);for(const x of t)gate.record(provider,{success:false,ticket:x});}
test('a stale success admitted before the circuit opened cannot close it',()=>{
  let now=0;const gate=halfOpenGate({failureThreshold:2,cooldownMs:100,now:()=>now});
  const late=gate.allow('openai').ticket;
  open(gate);
  assert.deepEqual(gate.record('openai',{success:true,ticket:late}),{state:'open',stale:true});
  assert.equal(gate.allow('openai').allowed,false);
  assert.equal(gate.snapshot()[0].state,'open');
});
test('a stale result cannot settle, cancel or duplicate the half-open probe',()=>{
  let now=0;const gate=halfOpenGate({failureThreshold:2,cooldownMs:100,now:()=>now});
  const lateFail=gate.allow('openai').ticket,lateOk=gate.allow('openai').ticket;
  open(gate);now=100;
  const probe=gate.allow('openai');assert.equal(probe.state,'half_open');
  assert.equal(gate.record('openai',{success:false,ticket:lateFail}).stale,true);
  assert.equal(gate.allow('openai').allowed,false,'stale failure must not free a second probe');
  assert.equal(gate.record('openai',{success:true,ticket:lateOk}).stale,true);
  assert.equal(gate.snapshot()[0].state,'half_open');
  assert.equal(gate.record('openai',{success:true,ticket:probe.ticket}).state,'closed');
  assert.equal(gate.allow('openai').allowed,true);
});
test('a stale failure from before the probe cannot reopen a circuit the probe closed',()=>{
  let now=0;const gate=halfOpenGate({failureThreshold:1,cooldownMs:10,now:()=>now});
  const late=gate.allow('openai').ticket;open(gate,'openai',1);now=10;
  const probe=gate.allow('openai').ticket;gate.record('openai',{success:true,ticket:probe});
  assert.equal(gate.record('openai',{success:false,ticket:late}).stale,true);
  assert.equal(gate.snapshot()[0].state,'closed');assert.equal(gate.snapshot()[0].failures,0);
});
test('tickets are single use, provider bound and unforgeable',()=>{
  const gate=halfOpenGate({failureThreshold:3,cooldownMs:10,now:()=>0});
  const t=gate.allow('openai').ticket;
  assert.throws(()=>gate.record('anthropic',{success:false,ticket:t}),{code:'invalid_half_open_ticket'});
  gate.record('openai',{success:false,ticket:t});
  assert.throws(()=>gate.record('openai',{success:false,ticket:t}),{code:'invalid_half_open_ticket'});
  for(const forged of [undefined,null,{},{provider:'openai',generation:0},'ticket',Object.freeze({})])
    assert.throws(()=>gate.record('openai',{success:false,ticket:forged}),{code:'invalid_half_open_ticket'});
  const other=halfOpenGate({failureThreshold:3,cooldownMs:10,now:()=>0}).allow('openai').ticket;
  assert.throws(()=>gate.record('openai',{success:true,ticket:other}),{code:'invalid_half_open_ticket'});
  assert.equal(gate.snapshot()[0].failures,1);
});
test('invalid clocks and configuration fail closed',()=>{
  assert.throws(()=>halfOpenGate({now:'x'}),{code:'invalid_half_open_config'});
  let now=0;const gate=halfOpenGate({failureThreshold:1,cooldownMs:10,now:()=>now});
  const t=gate.allow('p').ticket;now=NaN;
  assert.throws(()=>gate.record('p',{success:false,ticket:t}),{code:'invalid_half_open_clock'});
});
test('randomised concurrent completions never let more than one probe run or a stale result move the circuit',()=>{
  let seed=7;const rand=()=>{seed=(seed*1103515245+12345)%2147483648;return seed/2147483648;};
  for(let round=0;round<200;round++){
    let now=0;const gate=halfOpenGate({failureThreshold:1+Math.floor(rand()*3),cooldownMs:5,now:()=>now});
    const inflight=[];const first=gate.allow('p');inflight.push({t:first.ticket,probe:false,gen:0});
    for(let step=0;step<60;step++){
      now+=Math.floor(rand()*3);
      if(rand()<0.55){const a=gate.allow('p');if(a.allowed)inflight.push({t:a.ticket,probe:a.state==='half_open',gen:gate.snapshot()[0].generation});}
      else if(inflight.length){
        const [c]=inflight.splice(Math.floor(rand()*inflight.length),1);
        const before=gate.snapshot()[0];
        const r=gate.record('p',{success:rand()<0.5,ticket:c.t});
        const after=gate.snapshot()[0];
        if(c.gen!==before.generation){assert.equal(r.stale,true);assert.deepEqual(after,before);}
      }
      const probes=inflight.filter(x=>x.probe&&x.gen===gate.snapshot()[0].generation).length;
      assert.ok(probes<=1);
      if(gate.snapshot()[0].state!=='closed')assert.ok(inflight.every(x=>x.probe||x.gen!==gate.snapshot()[0].generation));
    }
  }
});
