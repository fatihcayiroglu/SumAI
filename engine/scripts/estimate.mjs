// Exact sum of canonical finite, nonnegative Number estimates, not exact billing.
// Keep the comparison in integer decimal units; convert only for presentation.
function decimal(n){
  if(typeof n!=='number'||!Number.isFinite(n)||n<0)throw new Error('invalid_estimate');
  const [coefficient,exp='0']=String(n).split('e');
  const [a,b='']=coefficient.split('.');
  return {n:BigInt(a+b),scale:Number(exp)-b.length};
}
export function sumCosts(terms,limit){
  const cap=limit===undefined?null:decimal(limit);
  const scale=Math.min(0,...terms.map(x=>x.scale),...(cap?[cap.scale]:[]));
  const units=x=>x.n*10n**BigInt(x.scale-scale);
  const sum=terms.reduce((a,b)=>a+units(b),0n);
  const value=Number(`${sum}e${scale}`);
  if(!Number.isFinite(value))throw new Error('invalid_estimate');
  return {value,exceeds:cap!==null&&sum>units(cap)};
}

export function sumEstimates(values,limit){return sumCosts(values.map(decimal),limit);}
// Preserve exact decimal cost through multiplication, division and nested reservations.
// Token counts are validated integers and rates are canonical finite Numbers.
export function usageCosts(inputTokens,outputTokens,rate){
  if(!Number.isSafeInteger(inputTokens)||inputTokens<0||!Number.isSafeInteger(outputTokens)||outputTokens<0)throw new Error('invalid_estimate');
  return [[inputTokens,rate.inputUsdPerMillion],[outputTokens,rate.outputUsdPerMillion]].map(([count,price])=>{const d=decimal(price);return {n:d.n*BigInt(count),scale:d.scale-6};});
}

// Compare unrounded nonnegative cost terms; unknown prices sort after known prices.
export function compareCosts(a,b){
  if(a===null||b===null)return a===b?0:a===null?1:-1;
  const scale=Math.min(0,...a.map(x=>x.scale),...b.map(x=>x.scale));
  const units=terms=>terms.reduce((sum,x)=>sum+x.n*10n**BigInt(x.scale-scale),0n);
  const x=units(a),y=units(b);return x===y?0:x<y?-1:1;
}
