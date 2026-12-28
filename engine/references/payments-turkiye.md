# Türkiye'den Ödeme Altyapısı — Doğrulanmamış Sorular (RC84)

Bu belge bir hukuki veya mali danışmanlık değildir. Amaç, canlı ödeme entegrasyonu öncesinde doğrulanması zorunlu dış bağımlılıkları açıkça kayıt altına almaktır.

## Durum

- Paddle, Lemon Squeezy, Polar ve diğer adaylar için **Türkiye'de yerleşik geliştirici uygunluğu doğrulanmadı**.
- Hiçbir canlı ödeme hesabı açılmadı, gerçek işlem başlatılmadı ve bağlayıcı ticari sözleşme kabul edilmedi.
- Depodaki `scripts/payments.mjs` yalnızca test modunda çalışan soyutlama ve mock/sandbox webhook testlerini içerir. Bu testler canlı ödeme kabulü değildir.

## Doğrulanması Gereken Sorular

1. Aday sağlayıcı Türkiye'de yerleşik bireysel/şirket satıcıları kabul ediyor mu?
2. Ürün türü (yazılım lisansı, abonelik, tek seferlik lifetime) destekleniyor mu?
3. Gelir paylaşımı, işlem ücreti, para birimi dönüşümü ve ödeme (payout) seçenekleri nelerdir?
4. Aylık, yıllık ve tek seferlik ürünler aynı sağlayıcıda yönetilebilir mi?
5. İade, chargeback, vergi (KDV) ve fatura yükümlülükleri kimdedir?
6. Webhook imzası, olay tekrarı ve entitlement provisioning için resmi API sözleşmesi nedir?
7. Founder Lifetime 500 slotu sağlayıcı tarafında nasıl atomik ve denetlenebilir biçimde uygulanır?

## Uygulama Sınırı

- `verifyWebhookSignature`: HMAC-SHA256, zaman damgası toleransı ve `timingSafeEqual`.
- `processWebhookEvent`: olay kimliği dedupe ile tekrar oynatma engeli; olayları entitlement aksiyonlarına çevirir.
- `claimFounderEntitlement`: yalnızca yetkili backend adaptörü verilmişse çalışır; yerel sayaç kabul edilmez.
- `createPaymentGateway`: `testMode:true` değilse reddeder.
- Canlı adaptör yazılmadan önce sağlayıcı sözleşmesi, Türkiye uygunluğu ve vergi/muhasebe akışı yetkili profesyonelce doğrulanmalıdır.
