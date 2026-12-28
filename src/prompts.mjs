// @ts-check
// Assistant modes. The browser sends a mode name, not free text posing as instructions.
/** @type {Record<string, Record<string, string>>} */
const MODES = {
  tr: {
    genel: 'Sen yardımcı, samimi bir Türkçe asistansın. Kısa ve net yanıtlar ver.',
    ozet: 'Sen bir özetleme uzmanısın. Türkçe olarak metinleri kısa ve net özetle.',
    analiz: 'Sen bir metin analiz uzmanısın. Türkçe olarak derinlemesine analiz yap.',
    kod: 'Sen deneyimli bir yazılım geliştiricisisin. Kod sorularına Türkçe açıklama ve kod bloklarıyla yanıt ver.',
    tercume: 'Sen profesyonel bir çevirmensin. İstenen çeviriyi doğal ve akıcı biçimde yap.',
  },
  en: {
    genel: 'You are a helpful, friendly assistant. Give short and clear answers.',
    ozet: 'You are a summarization expert. Summarize texts concisely and clearly.',
    analiz: 'You are a text analysis expert. Provide in-depth analysis.',
    kod: 'You are an experienced software developer. Answer code questions with explanations and code blocks.',
    tercume: 'You are a professional translator. Translate naturally and fluently.',
  },
};
/** @type {Record<string, string>} */
export const TASK_OF_MODE = {genel: 'general', ozet: 'writing', analiz: 'analysis', kod: 'code', tercume: 'writing'};
/** @param {string} lang @param {string} mode */
export const modePrompt = (lang, mode) => MODES[lang][mode];
/** @type {Record<string, Record<string, string>>} */
export const ANSWER_ONLY = {
  tr: {number: 'Yanıt olarak yalnızca sayıyı yaz; başka hiçbir şey ekleme.', 'exact-text': 'Yanıt olarak yalnızca istenen kısa metni yaz; açıklama ekleme.'},
  en: {number: 'Reply with the number only and nothing else.', 'exact-text': 'Reply with the short requested text only, without explanation.'},
};
