# SumAI 🚀

Birden çok yapay zekâ modelini yan yana veya sırayla çalıştıran, seçimin nedenini, maliyetini ve ne kadar doğrulandığını gösteren web asistanı. Yönlendirme, bütçe, gizlilik ve doğruluk kuralları **SumAI Agent RC103** motorundan gelir.

*(Tasarımı ve kodu yapay zekâ ile üretilmiştir.)*

## Özellikler

- **Çalışma şekilleri:** paralel yarış, otomatik yönlendirme, sıralı (yedekli) çalışma. Bulut: OpenAI, Anthropic, Gemini, DeepSeek, Groq, Mistral, xAI, OpenRouter, izinli özel uç nokta. Yerel: Ollama, LM Studio, llama.cpp, vLLM.
- **Kanıta dayalı seçim:** doğruluk yalnızca cevabı bilinen sorularla ölçülür ve %95 Wilson aralığıyla gösterilir. En az 10 örnek yoksa arayüz “yeterli doğrulama verisi yok” der. Hız, oy ve cevap uzunluğu doğruluğa katılmaz.
- **Maliyet:** gönderimden önce tahmin, sonra sağlayıcının bildirdiği token sayısından hesaplanan tutar; istek ve gün başına sınır. Fiyatı bilinmeyen model, sınır varken çalışmaz.
- **Gizlilik:** sağlayıcı bazında izin, yalnızca yerel modu, kendi API anahtarın (AES-256-GCM).
- Karşılaştırma, bağımsız değerlendirme, PDF/DOCX/PPTX/TXT ve resim, Türkçe/İngilizce, koyu/açık tema, mobil görünüm.

## Kurulum

Node.js 22.13 veya üstü gerekir.

```bash
git clone https://github.com/fatihcayiroglu/SumAI.git
cd SumAI
npm ci
cp .env.example .env
npm start
```

Tek başına, hesapsız denemek için `.env` içinde `SUMAI_AUTH_MODE=local` yap. Bu mod yalnızca `127.0.0.1` üzerinde açılır.

### Yayına alma

```bash
npm ci
npm run build
NODE_ENV=production npm start
```

1. `SUMAI_DATA_DIR` kalıcı bir diski göstermeli ve **tek sunucu kopyası** çalışmalı: çağrı planları ve hız sınırları bellektedir.
2. `SUMAI_VAULT_KEY` tanımla ve yedekle. Kaybolursa kullanıcıların anahtarları yeniden girilir.
3. Ters vekil arkasında `TRUST_PROXY=1` yap; HTTPS şarttır.
4. Paylaşılan sağlayıcı anahtarlarını giriş yapan herkes harcayabilir. `SUMAI_OPERATOR_KEYS` ile sınırla. Başkalarına sunuyorsan `SUMAI_LOCAL_MODELS=off` yap.
5. Alan adını Firebase Authentication › Authorized domains listesinde tut.

### Veri geçişi ve geri dönüş

Eski `userdata.json` dosyası yalnızca okunur, hiç değiştirilmez. Yeni kayıtlar `data/users/` altına yazılır. Eski sürüme dönmek için önceki commit'i çalıştırmak yeterlidir. Tarayıcıdaki sohbetler aynı anahtarda kalır ve iki sürüm de okuyabilir.

## Ortak motor

`engine/`, SumAI Agent'ın `package/` klasörünün bayt bayt kopyasıdır; `engine.lock.json` commit'i ve her dosyanın özetini sabitler. **Burada elle değiştirilmez.** Güncellemek için Agent'ta değişikliği yap, sonra:

```bash
node scripts/engine-sync.mjs <agent-klasörü>
```

Web tarafı motora yalnızca `src/engine.mjs` üzerinden erişir. Model listesi `config/models.json`, tarihli fiyatlar `config/pricing.json` içindedir. 90 günden eski fiyat “bilinmiyor” sayılır; dosyayı düzenli gözden geçir.

## Testler

| Komut | Ne doğrular |
| --- | --- |
| `npm run check` | motor bütünlüğü, lint, tipler, birim + HTTP + güvenlik testleri, üretim derlemesi |
| `npm run test:engine` | RC103'ün kendi regresyon testleri |
| `npm run test:e2e` | gerçek tarayıcıda arayüz (`npx playwright install chromium` gerekir) |
| `npm run test:memory` | web katmanı üzerinden 6000 model çağrısında bellek artışı |
| `npm run audit:deps` | bağımlılık açıkları |

Testlerdeki sağlayıcı cevapları **sahtedir**. Gerçek sağlayıcılarla çalıştığını kanıtlamaz.

## Bilinen sınırlar

- Resim analizi yalnızca Gemini ile yapılır; RC103 motoru metin içindir. Bütçe sınırı açıkken resim gönderilmez.
- Yerel modeller, tarayıcının değil **sunucunun** çalıştığı makinede çalışır.
- RC103, Ollama'ya yalnızca `http://127.0.0.1:11434` üzerinden bağlanır; eski `OLLAMA_URL` ayarı başka bir adresi gösteriyorsa yok sayılır.
- Gösterilen tutar bir hesaplamadır, sağlayıcı faturası değildir.
