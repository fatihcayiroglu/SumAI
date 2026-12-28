// JSON arrays always have own entries at each index. Reject holes in direct API input.
// Call after bounding length, so validation work is bounded by the caller's limit.
export function hasDenseEntries(items){
  for(let i=0;i<items.length;i++)if(!Object.hasOwn(items,i))return false;
  return true;
}
