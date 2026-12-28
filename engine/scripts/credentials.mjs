// Inspect exact configured keys and individually valid JSON string tokens, including
// quoted fragments in Markdown/prose. This is not a general secret scanner.
export function containsCredential(text,keys){
  if(!keys.length)return false;
  if(keys.some(key=>text.includes(key)))return true;
  if(!text.includes('\\'))return false;
  // Adjacent unescaped quote boundaries overlap: an unmatched prose quote must not
  // hide the opening quote of a later JSON token. Each interior span is scanned once.
  let start=-1,escaped=false;
  for(let i=0;i<text.length;i++){
    const c=text[i];
    if(c==='\\'){
      // Outside any candidate token (text start or after a control character) a
      // backslash cannot escape anything, so the next quote may open a token.
      if(start>=0){escaped=true;if(i+1<text.length)i++;}
      continue;
    }
    if(c==='"'){
      if(start>=0&&escaped){
        let value;
        try{value=JSON.parse(text.slice(start,i+1));}catch{/* Not a valid JSON string token. */}
        if(typeof value==='string'&&keys.some(key=>value.includes(key)))return true;
      }
      start=i;escaped=false;
    }else if(c.charCodeAt(0)<32){start=-1;escaped=false;}
  }
  return false;
}
