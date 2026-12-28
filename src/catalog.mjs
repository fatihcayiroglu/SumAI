// @ts-check
import {AppError} from './errors.mjs';
import {PROVIDERS, EXECUTABLE_PROVIDER_IDS, isLocalProvider, lookupPrice, validatePricingOptions} from './engine.mjs';

const MODEL_ID = /^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$/;
export const LABELS = {openai: 'OpenAI', anthropic: 'Anthropic', gemini: 'Google Gemini', deepseek: 'DeepSeek', groq: 'Groq', mistral: 'Mistral', xai: 'xAI',
  openrouter: 'OpenRouter', ollama: 'Ollama', lmstudio: 'LM Studio', llamacpp: 'llama.cpp', vllm: 'vLLM', custom: 'Custom'};
export const modelKey = (/** @type {string} */ provider, /** @type {string} */ model) => `${provider}:${model}`;
/** @param {unknown} provider @param {unknown} model @returns {{provider: string, model: string}} */
export function checkedModel(provider, model) {
  if (typeof provider !== 'string' || !EXECUTABLE_PROVIDER_IDS.includes(provider)) throw new AppError('invalid_provider');
  if (typeof model !== 'string' || !MODEL_ID.test(model) || model.includes('..')) throw new AppError('invalid_model');
  return {provider, model};
}
/** @param {import('./config.mjs').Config} config */
export function modelCatalog(config) {
  return config.models.map((/** @type {any} */ m) => m.provider === 'ollama' && m.default && config.ollamaModel ? {...m, model: config.ollamaModel, label: `${config.ollamaModel} (Ollama)`} : m)
    .filter((/** @type {any} */ m) => config.localModels || !isLocalProvider(m.provider));
}
/** @param {import('./config.mjs').Config} config @param {string} provider @param {string} model */
export function contextWindow(config, provider, model) {
  const known = modelCatalog(config).find((/** @type {any} */ m) => m.provider === provider && m.model === model);
  return known?.contextTokens ?? (isLocalProvider(provider) ? 8192 : 32_768);
}
/**
 * The dated operator catalog, with this user's own rates taking the place of its entries.
 * @param {import('./config.mjs').Config} config @param {import('./store.mjs').UserRecord} user
 */
export function pricingFor(config, user) {
  const own = Object.entries(user.rates);
  const entries = config.pricing.entries.filter((/** @type {any} */ e) => !Object.hasOwn(user.rates, modelKey(e.provider, e.model)));
  for (const [key, r] of own) {
    const [provider, ...rest] = key.split(':');
    entries.push({provider, model: rest.join(':'), currency: 'USD', effectiveFrom: r.setOn, retrievedAt: r.setOn, source: {kind: 'operator_entry', reference: 'entered by the user'},
      rates: {inputUsdPerMillion: r.inputUsdPerMillion, outputUsdPerMillion: r.outputUsdPerMillion}});
  }
  return {catalog: {...config.pricing, entries}, maxAgeDays: config.priceMaxAgeDays, onStale: 'unpriced'};
}
/** @param {ReturnType<typeof pricingFor>} pricing @param {string} provider @param {string} model @param {number} nowMs */
export function priceOf(pricing, provider, model, nowMs) {
  const found = lookupPrice(validatePricingOptions(pricing, EXECUTABLE_PROVIDER_IDS), provider, model, nowMs);
  return found.status === 'priced' ? found.entry : null;
}
/** @param {string} provider */
export const providerInfo = provider => PROVIDERS[/** @type {'openai'} */ (provider)];
