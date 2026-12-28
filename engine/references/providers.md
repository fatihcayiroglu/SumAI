# Sağlayıcı Kataloğu ve Yürütme Sınırları (RC84)

Bu belge `scripts/providers.mjs` içindeki tek yetenek kataloğunu ve çalışma zamanı güvenlik sınırlarını özetler. Katalogdaki yetenekler **yapılandırılmış beyanlardır**; model kalitesi, hesap kotası veya canlı servis uygunluğu garantisi değildir. Bilinmeyen yetenekler desteklenmiyor sayılır.

## Sağlayıcı Matrisi

| Kimlik | Mod | Tür | Uç nokta / Not | Anahtar ortamı | Model ortamı | Beyan edilen yetenekler |
|---|---|---|---|---|---|---|
| `openai` | BYOK | `openai` | `https://api.openai.com/v1/chat/completions` | `OPENAI_API_KEY` | `SUMAI_OPENAI_MODEL` | streaming, tools, structuredOutput, reasoning, concurrency |
| `anthropic` | BYOK | `anthropic` | `https://api.anthropic.com/v1/messages` | `ANTHROPIC_API_KEY` | `SUMAI_ANTHROPIC_MODEL` | streaming, tools, structuredOutput, reasoning, concurrency |
| `gemini` | BYOK | `gemini` | Google Gemini API | `GEMINI_API_KEY` | `SUMAI_GEMINI_MODEL` | streaming, tools, structuredOutput, reasoning, concurrency |
| `deepseek` | BYOK | `compatible` | `https://api.deepseek.com/chat/completions` | `DEEPSEEK_API_KEY` | `SUMAI_DEEPSEEK_MODEL` | streaming, tools, structuredOutput, reasoning, concurrency |
| `mistral` | BYOK | `compatible` | `https://api.mistral.ai/v1/chat/completions` | `MISTRAL_API_KEY` | `SUMAI_MISTRAL_MODEL` | streaming, tools, structuredOutput, concurrency |
| `xai` | BYOK | `compatible` | `https://api.x.ai/v1/chat/completions` | `XAI_API_KEY` | `SUMAI_XAI_MODEL` | streaming, tools, structuredOutput, reasoning, concurrency |
| `groq` | BYOK | `compatible` | `https://api.groq.com/openai/v1/chat/completions` | `GROQ_API_KEY` | `SUMAI_GROQ_MODEL` | streaming, tools, structuredOutput, concurrency |
| `openrouter` | BYOK | `compatible` | `https://openrouter.ai/api/v1/chat/completions` | `OPENROUTER_API_KEY` | `SUMAI_OPENROUTER_MODEL` | streaming, tools, structuredOutput, reasoning, concurrency |
| `custom` | BYOK | `compatible` | Alıcı tarafından yapılandırılan HTTPS uç noktası | `SUMAI_CUSTOM_API_KEY` | `SUMAI_CUSTOM_MODEL` | streaming, tools, structuredOutput |
| `ollama` | Yerel | `ollama` | `http://127.0.0.1:11434/api/chat` | — | `SUMAI_OLLAMA_MODEL` | streaming, tools, structuredOutput, concurrency |
| `lmstudio` | Yerel | `compatible` | `http://127.0.0.1:1234/v1/chat/completions` | — | `SUMAI_LMSTUDIO_MODEL` | streaming, tools, structuredOutput |
| `llamacpp` | Yerel | `compatible` | `http://127.0.0.1:8080/v1/chat/completions` | — | `SUMAI_LLAMACPP_MODEL` | streaming, structuredOutput |
| `vllm` | Yerel | `compatible` | `http://127.0.0.1:8000/v1/chat/completions` | — | `SUMAI_VLLM_MODEL` | streaming, tools, structuredOutput, concurrency |
| `agensi` | Agensi | `agensi` | Doğrulanmamış sınır; uç nokta/araç kimliği yok | — | — | Yok (fail-closed) |

## Davranış Kuralları

- `getProvider` ve `supports` prototip güvenli (`Object.hasOwn`) çalışır; bilinmeyen sağlayıcı/yetenek reddedilir.
- `providerCatalog()` katalog özetini döndürür; `EXECUTABLE_PROVIDER_IDS` Agensi'yi hariç tutar.
- `selectCapableTargets(targets, requirements)` yalnızca istenen tüm yetenekleri açıkça beyan eden hedefleri seçer. Sıra korunur, bilinmeyen yetenek desteklenmiyor sayılır, getter/accessor ve sembol alanları reddedilir.
- Yerel sağlayıcılar yalnızca sabit loopback uçlarına yönlendirilir; bulut onayı gerektirmez ve bulut çağrısı sayılmaz.
- `custom` sağlayıcı farklı hizmetlere işaret edebileceği için `history` ve `benchmark` kalıcı kanıt toplamından dışlanır.
- `doctor.mjs` geriye dönük uyumluluk için yedi tanılama sağlayıcısını (`openai`, `anthropic`, `gemini`, `deepseek`, `groq`, `ollama`, `custom`) korur; yeni katalog sağlayıcıları `providerCatalog()` ile görünür.
- Agensi için API, MCP metodu, araç kimliği veya faturalama uç noktası **uydurulmamıştır**. Entegrasyon `unverified_boundary` olarak kapalıdır; platform yetenekleri doğrulanana kadar yürütülemez.
- Tüm sağlayıcı testleri sentetik/mock veya loopback düzeyindedir. Canlı sağlayıcı kabulü yetkili kimlik bilgisi ve bütçe olmadan yapılmamıştır.
