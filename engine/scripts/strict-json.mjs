// Reject ambiguous JSON object names after normal syntax validation.
// Iterative scanning avoids recursion and compares decoded (not raw escaped) keys.
// Compare decimal values rather than raw spelling; permit 1.00, 1e0, etc.
// Reject only values that cannot round-trip through the canonical Number string.
function decimalIdentity(raw){
  const negative=raw[0]==='-';
  const [mantissa,exp='0']=(negative?raw.slice(1):raw).toLowerCase().split('e');
  const [whole,fraction='']=mantissa.split('.');
  const digits=(whole+fraction).replace(/^0+/,'');
  if(!digits)return '0';
  let end=digits.length;
  while(digits[end-1]==='0')end--;
  const significant=digits.slice(0,end);
  const exponent=Number(exp)-fraction.length+digits.length-significant.length;
  if(!Number.isSafeInteger(exponent))return null;
  return `${negative?'-':''}${significant}e${exponent}`;
}
function checkNumber(raw){
  const value=Number(raw);
  if(!Number.isFinite(value))throw new SyntaxError('inexact_json_number');
  const canonical=String(value);
  if(raw===canonical)return;
  const identity=decimalIdentity(raw);
  if(identity===null||identity!==decimalIdentity(canonical))throw new SyntaxError('inexact_json_number');
}
export function parseStrictJson(text,{exactNumbers=false}={}){
  if(typeof text!=='string')throw new SyntaxError('invalid_json');
  const parsed=JSON.parse(text);
  const stack=[];
  for(let i=0;i<text.length;i++){
    const c=text[i];
    if(c==='{')stack.push(new Set());
    else if(c==='[')stack.push(null);
    else if(c==='}'||c===']')stack.pop();
    else if(exactNumbers&&(c==='-'||(c>='0'&&c<='9'))){
      const start=i;
      // JSON.parse above has already validated the grammar; this only locates the token.
      while(i+1<text.length&&/[0-9eE.+-]/.test(text[i+1]))i++;
      checkNumber(text.slice(start,i+1));
    }
    else if(c==='"'){
      const start=i;
      // JSON.parse already established valid string syntax. Jump directly to each
      // quotation mark instead of walking every code unit in large response strings.
      // A quote closes the string only after an even run of backslashes.
      let quote=start;
      do{
        quote=text.indexOf('"',quote+1);
        if(quote<0)throw new SyntaxError('invalid_json');
        let backslashes=0;
        for(let j=quote-1;j>start&&text.charCodeAt(j)===92;j--)backslashes++;
        if(backslashes%2===0)break;
      }while(true);
      i=quote;
      const keys=stack.at(-1);
      if(keys){
        let next=i+1;while(next<text.length&&/[\x20\t\r\n]/.test(text[next]))next++;
        if(text[next]===':'){
          const key=JSON.parse(text.slice(start,i+1));
          if(keys.has(key))throw new SyntaxError('duplicate_json_key');
          keys.add(key);
        }
      }
    }
  }
  return parsed;
}
