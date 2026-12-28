// Shared protocol-specific completion classification. Reports are still unauthenticated.
const normal = new Map([
  ['openai',['stop']], ['deepseek',['stop']], ['groq',['stop']], ['custom',['stop']],
  ['mistral',['stop']], ['xai',['stop']], ['openrouter',['stop']],
  ['lmstudio',['stop']], ['llamacpp',['stop']], ['vllm',['stop']],
  ['ollama',['stop']], ['anthropic',['end_turn','stop_sequence']], ['gemini',['STOP']]
]);
const truncated = new Map([
  ['openai','length'], ['deepseek','length'], ['groq','length'], ['custom','length'],
  ['mistral','length'], ['xai','length'], ['openrouter','length'],
  ['lmstudio','length'], ['llamacpp','length'], ['vllm','length'],
  ['ollama','length'], ['anthropic','max_tokens'], ['gemini','MAX_TOKENS']
]);
export function isComplete(r){return r?.status==='ok'&&(normal.get(r.provider)?.includes(r.finish)??false);}
export function isTruncated(r){return r?.status==='ok'&&truncated.has(r.provider)&&truncated.get(r.provider)===r.finish;}
