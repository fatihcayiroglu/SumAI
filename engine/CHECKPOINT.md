# SumAI Agent — CHECKPOINT

## Mevcut Sürüm ve Kaynak Durumu

- Çalışma ağacı: `C:\Users\fatih\SumAI-Agent`
- Sürüm kimliği: `1.0-rc88` (`scripts/release-info.mjs`, `testCount:1264`); önceki adaylar `1.0-rc87` (`testCount:1240`), `1.0-rc86` (`testCount:1190`), `1.0-rc85` (`testCount:1159`) ve `1.0-rc84` (`testCount:1137`)
- Kaynak modülleri: 71 `scripts/*.mjs`
- Test dosyaları: 112 `tests/*.test.mjs` (RC85: +4, RC86: +4, RC87: +7, RC88: +3 yeni dosya)
- Toplam regresyon testi: 1264 (Linux x64 Node.js v22.23.5: 1264 PASS, 0 FAIL, 0 SKIP; ayrıca sembolik bağlantılı TMPDIR ile). Agensi dağıtım testleri paket dışında, depo kökünde `agensi/tests/` altındadır. RC85 dokuz ortamlı matrisi 1159/1159, RC86 matrisi 1190/1190 ile geçti. RC87 matris sonucu depo kökündeki `TAKEOVER_PROGRESS.md` dosyasındadır (checkpoint manifest kapsamında olduğu için CI sonucundan önce yazılır).
- Son bütünlük doğrulaması: `integrity_ok`, 200 dosya (manifest depo kökündeki `tools/regenerate-manifest.mjs` ile üretildi; araç RC84 manifestini bayt bayt yeniden üretir); güncel manifest SHA-256 değeri `MANIFEST.sha256` ve dış teslim raporunda kayıtlıdır (checkpoint kendisi manifest kapsamında olduğu için burada tekrarlanmaz)
- Git: `sumai-agent-agensi-readiness` dalı (taban `sumai-agent-beta-validation`, onun tabanı `sumai-agent-rc87`; RC87 dalının tabanı `sumai-agent-rc86`, onun tabanı `sumai-agent-rc85`). Ayrıntılı ilerleme kaydı depo kökünde `TAKEOVER_PROGRESS.md`.

## Bu Oturumda Tamamlanan İşler

### RC79 — Kritik düzeltmeler (önceki oturumlardan devralındı, doğrulandı)
- `acceptance-batch.mjs`: iç içe hedef nesnelerinde getter çalıştırmadan doğrulama; hatalı girdi sözleşmesi `invalid_batch_input` olarak korunuyor.
- `atomic-storage.mjs`: sahipsiz geçici dosya temizliğinde yaş tek başına ölçüt değil; sahip süreç/ PID yeniden kullanımı, eşzamanlı temizlik, izin hataları ve platform farkları güvenli biçimde ele alınıyor. Yayın, dayanıklılık ve temizlik sonuçları ayrıştırıldı; yayın sonrası EPERM başarıyı hataya çevirmiyor.
- `sse.mjs`: sağlayıcı protokollerine göre `[DONE]` sonrası içerik, yinelenen sonlandırma, kesik yanıt ve eksik UTF-8 dizileri reddediliyor.
- `resilience.mjs`, `race.mjs`, `policy.mjs` ve ilgili taşıma sağlayıcıları: retry/backoff/jitter/cooldown/half-open yardımcıları ana yürütme yoluna güvenli biçimde bağlandı; toplam istek, token, maliyet, iptal ve süre bütçeleri korunuyor. Retry'ler idempotent görev kimliği ve harcama politikasıyla sınırlandırıldı.

### RC80 — Kaynak geneli güvenlik ve mimari sertleştirme
- Getter/accessor çalıştırmayan, prototip kirlenmesine kapalı, seyrek dizi ve sembol alanlarını reddeden merkezi sınır doğrulamaları.
- `snapshotRequest` ve `snapshotEnv` ile güvenilmeyen nesne ve ortam sınırları; tüm genel modüllerde tutarlı kullanım.
- Judge izolasyonu, yanıt birleştirme, sağlayıcı yönlendirme, devre kesici, geri dönüş, iptal, SSRF/DNS yeniden bağlama, TLS doğrulama, kimlik bilgisi ve log redaksiyonu kontrolleri gözden geçirildi.
- Değişken adları, mükerrer doğrulama ve hata sözleşmeleri merkezileştirildi; mevcut genel arayüzler korundu.

### RC81 — Sağlayıcı, maliyet ve dağıtım mimarisi
- `providers.mjs`: BYOK bulut (`openai`, `anthropic`, `gemini`, `deepseek`, `mistral`, `xai`, `groq`, `openrouter`, `custom`), yerel (`ollama`, `lmstudio`, `llamacpp`, `vllm`) ve `agensi` sınırı için yetenek kataloğu (`streaming`, `tools`, `structuredOutput`, `reasoning`, `concurrency`).
- `selectCapableTargets` bilinmeyen yetenekleri desteklenmiyor sayar; sıra korunur; getter reddedilir. Agensi API/MCP/araç kimlikleri uydurulmadı; `integration:'unverified_boundary'` olarak işaretlendi.
- Yeni bulut ve yerel sağlayıcılar `race` planlama/dağıtımına bağlandı; yerel uçlar yalnızca sabit loopback adresleriyle sınırlı; yeni yerel sağlayıcılar bulut onayı gerektirmez.
- `cost-policy.mjs`: görev/günlük/aylık harcama limitleri, açık onay, tahmin-gerçek mutabakatı, bilinmeyen fiyat uyarıları ve onaysız ücretli çağrı engeli.
- `history.mjs` ve `benchmark.mjs`: `custom` sağlayıcı kanıt/rapor toplamından dışlanmaya devam ediyor; `doctor.mjs` geriye dönük uyumluluk için yedi tanılama sağlayıcısını koruyor, yeni katalog `providerCatalog()` üzerinden sunuluyor.

### RC82 — Ticari planlar, lisanslama ve görev muhasebesi
- `plans.mjs`: tek merkezde `free`, `pro_monthly`, `pro_annual`, `founder_lifetime`; Free 100 toplam / 20 gelişmiş görev/ay; Pro ve Founder sınırsız ve eşdeğer özellik matrisi; Founder 500 lisans sınırı; UTC ay penceresi.
- `license.mjs`: Ed25519 imzalı entitlement, açık anahtarla çevrimdışı doğrulama, şema sürümü, plan, yayın/bitiş, cihaz bağlama, iptal listesi, anahtar rotasyonu (`keyId`) ve grace süresi. Founder Lifetime `expiresAt:null`; abonelikler sonlu bitiş zorunlu. Özel anahtar dağıtılmıyor; test anahtarları yalnızca testlerde üretiliyor.
- `usage-accounting.mjs`: atomik rezervasyon/commit/release, idempotent `taskId`, dosya kilidi + süreç içi mutex, lease kurtarma, bozuk durum dosyasında sessiz sıfırlama yok, UTC ay dönümü ve saat geri alma güvenliği. Bir mantıksal görev bir kez sayılır; başarısız/iptal görev kotayı serbest bırakır. Yerel kotanın kurcalamaya karşı kanıtlanamaz olduğu açıkça belgelenmiştir.

### RC83 — Ödeme ve abonelik altyapısı
- `payments.mjs`: HMAC-SHA256 webhook imza doğrulaması (zaman damgası, tolerans, `timingSafeEqual`), olay kimliği ile tekrar oynatma engeli, checkout/yenileme/iptal/iade/chargeback olaylarının entitlement aksiyonlarına dönüştürülmesi.
- Founder Lifetime 500 slot yalnızca yetkili ticari backend (`claimFounderEntitlement`) üzerinden; yerel sayaç reddedilir.
- Ödeme geçidi adaptörü yalnızca `testMode:true` ile çalışır; canlı ödeme hesabı/işlem ve gerçek sözleşme yoktur. Testler mock/sandbox seviyesindedir; canlı ödeme kabulü değildir.

### RC84 — Ticari yürütme entegrasyonu ve kapanış
- `commercial-gate.mjs`: bilinen fakat plana dahil olmayan özellik `feature_not_entitled`, bilinmeyen özellik `invalid_feature` döndürür; `executeGatedTask` başarı koşulunu doğrular ve başarısız/istisnalı mantıksal görevlerde rezervasyonu serbest bırakır. Harici sağlayıcı ücreti oluşmuş olabileceği açıkça belgelenir.
- `task-orchestrator.mjs`: `runCommercialRace`, `runCommercialJudge`, `runCommercialCombined`; `race`/`judge`/`combined` planlarından tahmini maliyet çıkarır, fiyat belirlenemiyorsa `missing_price_estimate` ile rezervasyon öncesi reddeder, harcama politikası ve entitlement kapısından geçirir. Çoklu hedef yarışı ve judge/combined görevleri gelişmiş görev sayılır; başarısızlıkta kota iadesi yapılır.
- `tests/rc84-commercial-gate.test.mjs` (9 test) ve `tests/rc84-orchestrator-integration.test.mjs` (7 test) eklendi; sağlayıcı kataloğu kaynaklı regresyonlar giderildi.
- Yeni belgeler: `references/providers.md`, `references/commercial.md`, `references/payments-turkiye.md`; `references/marketplace-draft.md` sağlayıcı kataloğuyla uyumlu hale getirildi.

### RC85 — Bağımsız tam kaynak denetimi ve doğrulanmış düzeltmeler (Claude devralma)
Her bulgu değiştirilmemiş RC84 kodunda çalıştırılabilir bir yeniden üretimle doğrulandı; her biri için önce başarısız olan, düzeltmeden sonra geçen regresyon testi eklendi. Mevcut hiçbir doğrulama zayıflatılmadı, silinmedi veya atlanmadı.
- `usage-accounting.mjs` (P1): kilit bekleme süresi dondurulmuş saatle hesaplandığı için `lockTimeoutMs` hiç devreye girmiyor, canlı bir kilit sahibi karşısında işlem süresiz askıda kalıyordu; bayat kilit tespiti de bekleme boyunca güncellenmiyordu. Bekleme artık monoton saatle sınırlı, bayatlık her turda yeniden değerlendiriliyor. Oluşturma ile yazma arasında çöken süreçten kalan boş/okunamaz kilit dosya yaşıyla geri alınıyor. Kilit sahiplik jetonu taşıyor; işlem başka sahibin kilidini silmiyor; bayat kilit atomik olarak kenara taşınıp içeriği doğrulanmadan silinmiyor. `months` alanı dizi olan durum dosyası artık bozuk sayılıyor.
- `task-orchestrator.mjs` (P1): açık `estimateUsd` belirlenebilir planlı tahmini düşürüp fiyatlı bulut görevini harcama limitinin altına sokabiliyordu (`estimateUsd:0` ile 1 ücretli çağrı doğrulandı); artık açık tahmin yalnızca yükseltebilir. Çok hedefli yarış `advanced:false` ile standart göreve düşürülebiliyordu; artık reddediliyor. İstek ve ortam bir kez anlık görüntüleniyor; planlanan/rezerve edilen istek ile yürütülen istek aynı.
- `cost-policy.mjs` (P1): yalnızca kendi veri alanları okunuyor; kalıtılmış veya prototip kirlenmesiyle gelen limitler (ör. `Infinity`) yok sayılıyor.
- `license.mjs` (P1): saat imzalı `issuedAt` değerinden önceyse (saat geri alma) entitlement `clock_before_issue` ile reddediliyor; tolerans `maxClockSkewMs` (varsayılan 5 dk, en çok 24 sa).
- `commercial-gate.mjs` (P2): yürütme sonrası commit hatası sonucu kaybetmiyor; hata `executed:true` ve `result` taşıyor.
- `combined.mjs` (P1): rezervasyon çağrı sayısı yarış yeniden denemelerini içermiyordu; `maxCalls` aşılabiliyordu.
- `race.mjs` (P1/P2): yeniden denemede önceki başarısız denemeler gözlenen maliyette 0 sayılıyordu (artık `null`); başka hedef devre kesiciyi açtıktan sonra bekleme sonrası yeniden deneme gönderilmiyor.
- `credentials.mjs` (P2): satır sonu ve başıboş ters eğik çizgiden sonra gelen kaçışlı kimlik bilgisi tespit edilemiyordu.
- `providers.mjs` (P2): `selectCapableTargets` hedef getter'larını çalıştırmıyor (kontrol/kullanım yarışı kapandı).
- `sse.mjs` (P2): bekleyen okuma sırasında iptal artık sonuçlanıyor ve kaynak serbest bırakılıyor; tamponunu yeniden kullanan üreticilerin parçaları kopyalanıyor.
- `atomic-storage.mjs` (P2): sahip kaydı yazımı başarısız olunca kalan `.owner` temizleniyor; kesilmiş/sırasız taramada yalnız sahip kaydı silinip geçici dosya kalıcı yetim bırakılmıyor.
- `tests/rc84-commercial-gate.test.mjs` (test bütünlüğü): imza kurcalama fixture'ı son iki base64url karakterini `AA` yaparak oluşturuluyordu; Ed25519 S değerinin son baytının üst bitleri çoğunlukla sıfır olduğundan bu, anahtarların ~%6'sında imzayı hiç değiştirmiyor ve test rastgele başarısız oluyordu (4000 anahtarda 229 kez doğrulandı). Kurcalama artık R'nin bir bitini çevirerek deterministik; doğrulama aynı.
- `scripts/main-module.mjs` (yeni) + 29 CLI betiği: giriş noktası denetimi `import.meta.url` ile `process.argv[1]` URL'sini düz karşılaştırıyordu; Node ana modülü sembolik bağlantıları çözerek yüklediği için bağlantılı bir yoldan (macOS geçici dizini `/var` → `/private/var`) çalıştırılan her CLI hiçbir şey yazmadan 0 koduyla çıkıyordu. Artık kanonik yollar karşılaştırılıyor. Test: `tests/rc85-main-module.test.mjs` (2 test).
- `tests/release.test.mjs`: symlink testi bayt-özdeş hedeflerle güçlendirildi (yalnız bağlantı tespiti reddi açıklayabilir); Windows'ta yetkisiz dosya symlink'i EPERM verirse gerçek NTFS junction ile dizin bağlantısı ayrıca sınanıyor ve kullanılan mekanizma tanı satırında raporlanıyor. GitHub Actions Windows (Node 22.24.0/24.24.0/26.15.0) çalıştırmasında geçti.

### RC86 — Kalan dört P2 bulgusunun mimari düzeltmesi (sahip onaylı)
Sahip, `TAKEOVER_PROGRESS.md` içindeki dört P2 bulgusu için mimari değişikliğe onay verdi. Her değişiklik için RC85 kodunda başarısız olan regresyon, hata enjeksiyonu veya eşzamanlılık testi eklendi.
- `resilience.mjs` `halfOpenGate`: sağlayıcı başına nesil sayacı ve tek kullanımlık jetonlar. `allow()` bir `ticket` döndürür; `record()` jetonsuz, yabancı veya tekrar kullanılan jetonu `invalid_half_open_ticket` ile reddeder. Durum her değiştiğinde (açılma, deneme kabulü, deneme sonucu) nesil artar; eski nesilden gelen geç sonuç `stale:true` döner ve devreyi kapatamaz, yarı açık denemeyi bozamaz. Yalnız deneme jetonu yarı açık durumu sonuçlandırır. `tests/rc79-resilience.test.mjs` içindeki jetonsuz kullanım, onaylı tasarım düzeltmesi olarak jetonlu çağrıya güncellendi (açıklama satırıyla). Yarış yolu (`race.mjs`) çalıştırma kapsamlı `breaker` kullandığı için etkilenmedi.
- `atomic-storage.mjs`: yeni `syncDirectoryDurability` klasör diske yazımını platforma göre `synced`, `unsupported` (Windows'ta EPERM/EISDIR/EINVAL/EACCES, POSIX'te EINVAL/ENOTSUP) veya `failed` olarak raporlar; EINTR/EAGAIN bir kez yeniden denenir. Sonuçta `directory` ve `guarantee` (`crash_durable`/`content_only`) alanları var; eski alanlar korunuyor. Hard link desteklemeyen dosya sistemlerinde (FAT/exFAT) yayın, hedefin yokluğu doğrulanarak rename ile yapılır ve `publication:'checked_rename'`, `exclusive:false` raporlanır; mevcut dosya asla ezilmez.
- `history.mjs` artık klasörü de diske yazar. `usage-accounting.mjs` her durum yazımından sonra klasörü diske yazar; `failed` durumunda `usage_durability_failed` ile kapalı başarısız olur, desteklenmeyen platformda `content_only` raporlar. `reserve/commit/release/recover` sonuçlarında `durability` alanı var.
- `host-install.mjs`: kurulum proje kökündeki `.sumai-install-XXXXXX` hazırlık alanına günlük (`install.json`) ile kopyalanır, her dosya diske yazılır, kaynak manifestiyle doğrulanır ve boş yuvaya tek `rename` ile yayımlanır (dolu yuva asla değiştirilmez). Yayından sonraki hata kopyayı görünmez alana geri taşır. Yeni `recoverHostInstall` (CLI `--recover`) tam ve doğrulanmış hazırlığı boş yuvaya taşır, eksik olanı siler, yabancı içerik ve başka ana bilgisayar alanlarına dokunmaz. `host-upgrade.mjs` klasörleri diske yazar, `durability` raporlar; yeni `recoverHostUpgrade` iki rename arasında kesilen yükseltmeyi yalnız rename ile tamamlar veya önceki sürüme döndürür, hiçbir şey silmez.
- CI şablonları: `ci-matrix-template.yml` paket kökü varsayımı yerine `package/**` ve `node package/scripts/test-all.mjs` kullanıyor; iki şablonun aynı düzeni kullandığı testle sabitlendi. Etkin iş akışı `sumai-release-matrix.yml` adıyla `sumai-agent-rc*` dallarında çalışıyor.
- Etkileşim denetimi: `commercial-gate.mjs` başarısız mantıksal görevden sonra serbest bırakma hatası alırsa (artık dayanıklılık hatası dahil) sağlayıcının çağrıldığını gizliyordu; hata artık `executed:true`, `taskId`, `result` taşıyor (`runCommercialRace` başarısız yarışta bu yoldan geçer). Rezervasyon dayanıklılığı doğrulanamazsa sağlayıcı çağrılmaz; rezervasyon kira süresi boyunca diskte kalır ve aynı görev kimliğiyle tekrar deneme çift çalıştırma yapmaz.
- Yeni testler: `rc86-circuit-generation` (6), `rc86-durability` (7), `rc86-install-recovery` (11, alt süreçte gerçek çökme ve 4 eşzamanlı kurulum dahil), `rc86-interactions` (6), `rc52-ci-pins` +1.

### RC88 — Agensi pazar yeri hazırlığı (sahip onaylı, sıfır bütçe)
- `task-orchestrator.mjs`: `runCommercialTask` ve `commercialTaskPlan`. Yarış ve açıkça onaylı tek hakem incelemesi tek mantıksal görev, tek rezervasyon ve tek kullanım birimidir; hakemin en kötü durum tahmini rezervasyondan önce harcama politikasına dahil edilir. Ayrıntı: `references/commercial.md`.
- `trace-export.mjs`: komut satırı (stdin JSON, açık `optIn`, isteğe bağlı `--save-new` yalnızca yeni dosya).
- Paket dışı: depo kökünde `agensi/` (deterministik paketleyici, Agensi `SKILL.md` şablonu, dağıtım testleri, rapor ve teslim ZIP'i). Kaynak ağacı tektir; Agensi betikleri bu modüllerden üretilir.
- `preflight.mjs` ve `evidence-run.mjs`: GitHub Windows ortamında tüm testler geçtiği hâlde önkontrol içindeki paket 120 sn süre sınırını aştı. Sınır 240 sn'ye, önkontrol bütçesi 270 sn'ye çıkarıldı (bellek kapısı 240 sn; toplam 12 dakikalık iş sınırının içinde). Başarısızlık artık aşamayı (`stage`), süre aşımını (`timedOut`) ve yalnızca sabit önkontrol kodunu (`reason`) bildirir. Hiçbir test değiştirilmedi.
- Yeni testler: `rc88-commercial-task` (15), `rc88-trace-cli` (3), `rc88-evidence-budget` (6).

### RC87 — Yayın yarışı düzeltmesi ve ürün iyileştirmeleri (sahip onaylı)
Önce kontrol-sonra-rename yarışları kapatıldı, ardından sekiz ürün maddesi denetlenip uygulandı. Canlı sağlayıcı çağrısı, ödeme, yayın veya kararlı sürüm yapılmadı.
- `exclusive-publish.mjs` (yeni): klasör yayını Windows'ta değiştirmeyen rename ile (`guaranteed`), POSIX'te `mkdir` sahiplenmesi ve kendi boş klasörümüze rename ile (`claimed`). `host-install.mjs` ve `host-upgrade.mjs` bunu kullanır; günlük `staging`/`publishing` aşaması tutar, kurtarma yalnız kendi boş sahiplik klasörünü kaldırır.
- `atomic-storage.mjs`: `requireExclusive:true` iken hard link yoksa kapalı başarısız; sonuçta `atomic`, `exclusivity` (`guaranteed`/`none`) ve dayanıklılık ayrı alanlar. `history.mjs` `saveNew` bu modu kullanır. `usage-accounting.mjs` kilidi yazımdan hemen önce yeniden doğrular (`usage_lock_lost`).
- `tests/rc86-install-recovery.test.mjs` içindeki tek bir doğrulama, onaylı tasarım düzeltmesi olarak güncellendi: tam hazırlıktan sonra çökmede POSIX'te boş sahiplik klasörü görünür, Windows'ta görünmez (açıklama satırıyla). Başka RC86 testi değişmedi.
- Gizlilik (`privacy-policy.mjs`): `local_only` ve `allowlist`, operatör beyanları (kaynak, tarih, en fazla 180 gün), gereksinimler; yönlendirmeden önce çalıştığı için yedek, yeniden deneme ve hakem çağrılarını da kapsar. Birleşik akış aynı politikayı ister.
- Yönlendirme (`route.mjs`): isteğe bağlı oturum yapışkanlığı (`routing.session.previousTargetId`), önbellek sürekliliği raporu.
- Fiyatlandırma (`pricing.mjs`): sürümlü katalog, kaynak ve tarih, tazelik (`refuse`/`unpriced`), önbellekli/yazma/çıktı kategorileri; bilinmeyen kategori maliyeti `null` yapar, sıfır saymaz. Tahminler fatura değildir.
- Doğrulama: `schema-check.mjs` sınırlı JSON Schema alt kümesi (`json-schema` denetimi); `isolated-test.mjs` yalnız açık yetkiyle, izin modeli kısıtlı alt Node sürecinde aday kod testi. Model tarafından üretilen komutlar asla çalıştırılmaz.
- Hakem: yapılandırılmış rubrik (en fazla 8 ölçüt), tutarlılık raporu; `judge-calibration.mjs` ile çoğunluk/ayrışma ve etiketli vakalarda hakem doğruluğu.
- `trace-export.mjs`: yalnız açık onayla, izin listesinden kurulan iz; istem hiç dışa aktarılmaz, yanıt metni SHA-256 özetidir, yapılandırılmış anahtar içeren metin saklanır; dosya mevcut dosyanın üzerine yazmaz.
- `references/web-integration-boundaries.md`: SumAI Web için taşınabilir çekirdek modüller ve Node'a bağlı modüller; `rc87-web-boundaries` testi sınırı sabitler. Kod taşınmadı.
- `references/live-acceptance.md`: kontrollü beta için sahip onaylı çok sağlayıcılı, gizlilik/fiyat, fatura mutabakatı ve ajan barındırıcı kabul prosedürü (çalıştırılmadı).
- `integrity.mjs`: paket envanter sınırı 200'den 300 dosyaya (girdi sınırı 400'den 600'e) yükseltildi; RC87 dosyalarıyla paket diskte manifest dahil 201 dosyaya çıktı. Sınır testi `rc24-package-size` içinde.
- Yeni testler: `rc87-exclusive-publication` (13), `rc87-privacy-routing` (7), `rc87-pricing` (9), `rc87-judge-calibration` (4), `rc87-verification` (7), `rc87-trace-export` (6), `rc87-web-boundaries` (3), `rc24-package-size` +1.

## RC88 Test Komutları ve Gerçek Sonuçlar (Linux x64, Node.js v22.23.5)

- `node scripts/integrity.mjs` → `integrity_ok`, 202 dosya.
- `node scripts/test-all.mjs` → 1264 test, 1264 PASS, 0 FAIL/SKIP/TODO/CANCELLED (normal ve sembolik bağlantılı TMPDIR).
- `node scripts/preflight.mjs` → `offline_preflight_pass` (1.0-rc88).
- Depo kökünden `node --test agensi/tests/agensi-distribution.test.mjs` ve `node --test verification/rc87-beta-journeys.test.mjs`: sonuçlar `TAKEOVER_PROGRESS.md` ve `agensi/reports/` içinde.

## RC87 Test Komutları ve Gerçek Sonuçlar (Linux x64, Node.js v22.23.5)

- `node scripts/integrity.mjs` → `integrity_ok`, 200 dosya.
- `node scripts/test-all.mjs` → 1240 test, 1240 PASS, 0 FAIL/SKIP/TODO/CANCELLED (normal ve sembolik bağlantılı TMPDIR).
- `node scripts/preflight.mjs` → `offline_preflight_pass` (1.0-rc87).

## RC86 Test Komutları ve Gerçek Sonuçlar (Linux x64, Node.js v22.23.5)

- `node scripts/integrity.mjs` → `integrity_ok`, 185 dosya.
- `node scripts/test-all.mjs` → 1190 test, 1190 PASS, 0 FAIL/SKIP/TODO/CANCELLED (normal ve sembolik bağlantılı TMPDIR).
- `node scripts/preflight.mjs` → `offline_preflight_pass` (1.0-rc86).

## RC85 Test Komutları ve Gerçek Sonuçlar (Linux x64, Node.js v22.23.5)

- `node scripts/integrity.mjs` → `integrity_ok`, 181 dosya.
- `node scripts/test-all.mjs` → 1159 test, 1159 PASS, 0 FAIL/SKIP/TODO/CANCELLED.
- `node scripts/preflight.mjs` → `offline_preflight_pass` (1.0-rc85).
- Ayrıntılı komutlar, çıkış kodları ve kalan iş listesi: depo kökünde `TAKEOVER_PROGRESS.md`.

## RC84 Test Komutları ve Gerçek Sonuçlar (Windows, Node.js v26.13.0)

- Odaklı RC81/RC84: `rtk proxy node --test tests/rc84-commercial-gate.test.mjs tests/rc84-orchestrator-integration.test.mjs tests/rc81-runtime-providers.test.mjs` → **22/22 PASS**.
- Tam paket: `rtk proxy cmd /c "node scripts/test-all.mjs > %TEMP%\sumai-rc84-full.log 2>&1"` → **1137 test, 1136 PASS, 1 FAIL, 0 SKIP** (süre ~20.7 sn).
- Tek hata: `tests/release.test.mjs` → `integrity rejects symlink payload`; Windows ortamı symlink fixture oluştururken `EPERM` veriyor. Test zayıflatılmadı; ürün hatası değil ortam izni.
- Bellek kapısı: `node --expose-gc scripts/memory-gate.mjs` → `retention_gate_pass` (version `1.0-rc84`, 1000 tur, 6000 çağrı, p50 47.65 ms, p95 56.71 ms, peakConcurrent 2, peakRssKiB 146604, heapUsed growth 151424 B / limit 8388608 B, arrayBuffers 0, external 0). Sentetik loopback; üretim yükü veya sızıntısızlık kanıtı değildir.
- HTTP soak: `sumai-rc84-http-soak.log` → `fixture_passed` (100 tur, 600 çağrı, p50 53.41 ms, p95 66.72 ms, peakConcurrent 2, processPeakRssKiB 132928).
- Bellek profili: `sumai-rc84-memory-profile.log` → `fixture_passed` (200 tur, 1200 çağrı, p50 54.36 ms, p95 66.44 ms, peakRssKiB 122780).
- Bütünlük: `rtk proxy node scripts/integrity.mjs` → `integrity_ok` (176 dosya; güncel manifest SHA-256 değeri dış teslim raporunda kayıtlıdır).
- Önceki loglar: `%TEMP%\sumai-rc78-baseline.log`, `sumai-rc79-full3.log`, `sumai-rc80-full.log`, `sumai-rc83-full.log`.

## Bilinen Sınırlamalar ve Altyapı Engelleri

- Dokuz ortamlı CI matrisi (Windows/Linux/macOS × 3 Node.js) GitHub Actions'ta genel test deposunda çalıştırılıyor (RC85: 9/9). Bu regresyon kanıtıdır; `references/ci-final-template.yml` ile özel depoda yapılacak son kabul çalıştırması sahibin adımıdır.
- Linux üzerinde daha önce raporlanan 1050/1051 sonucu bu makinede bağımsız olarak yeniden üretilmedi; güncel doğrulama Windows Node.js v26.13.0 sonucudur.
- Gerçek sağlayıcı kabul testleri için yetkili kimlik bilgisi ve bütçe yok; tüm sağlayıcı testleri mock/loopback düzeyindedir. Canlı kabul olarak sunulmamalıdır.
- Windows symlink fixture kısıtı nedeniyle 1 test bu ortamda başarısız; Linux/macOS veya yükseltilmiş Windows ortamında ayrıca doğrulanmalıdır.
- Canlı ödeme hesabı, gerçek işlem, marketplace yayını, hukuki/vergi teyidi ve ticari sözleşme için yetki yok. Paddle/Lemon Squeezy/Polar Türkiye uygunluğu doğrulanmadı; `references/payments-turkiye.md` açık soruları listeliyor.
- Agensi'nin belgelenmemiş API/MCP/araç kimlikleri, faturalama, abonelik ve entitlement yetenekleri doğrulanmadı; yalnızca açık bir `unverified_boundary` vardır.
- `v1.0.0` kararlı sürüm etiketi verilmedi; son aday `1.0-rc87`'dir (dokuz ortam sonucu `TAKEOVER_PROGRESS.md` içinde).
- Klasör diske yazımı Windows'ta Node.js üzerinden desteklenmiyor; orada sonuçlar dürüstçe `content_only` raporlanır. RC87'den itibaren klasör yayını Windows'ta işletim sistemi garantili (dolu ya da boş mevcut hedef reddedilir); POSIX'te `mkdir` ile hedef sahiplenilir ve rename yalnız kendi boş sahiplik klasörümüzü değiştirir (`exclusivity:'claimed'`). Node.js'te `RENAME_NOREPLACE` olmadığı için, aynı kullanıcı olarak çalışan bir dış yazarın sahiplik klasörümüzü silip yerine boş klasör koyduğu son pencere POSIX'te kapatılamaz; bu durum belgelenmiştir.
- Hard link desteklemeyen dosya sistemlerinde (FAT/exFAT) `requireExclusive:true` ile dosya yayını `exclusive_publication_unsupported` ile kapalı başarısız olur (geçmiş ve izleme dosyaları bu modu kullanır); diğer yollar `exclusivity:'none'` raporlar.
- Kullanım kilidi yazımdan hemen önce yeniden doğrulanır (`usage_lock_lost`); doğrulama ile rename arasındaki çok dar pencere kalıcıdır ve belgelenmiştir.
- İzole test çalıştırma Node izin modelini kullanır; Node 22/24'te ağ erişimi kısıtlanamaz ve bu dürüstçe raporlanır (`acceptUnrestrictedNetwork` olmadan reddedilir). Windows'ta Node.js süreç başlatıcısı PATH, TEMP, USERNAME gibi sistem değişkenlerini her zaman aktarır; rapor bunu `cleared_except_windows_system_variables` olarak belirtir. İşletim sistemi korumalı alanı değildir.
- Gizlilik beyanları (eğitim yok, saklama süresi) operatör tarafından girilir; SumAI bunları doğrulamaz, yalnız eksik/eski/yetersiz olanları reddeder.

## Sonraki Adım

- Dış teslim klasöründe RC84 ZIP'i, SHA-256, manifest ve raporları üretip doğrulamak; ardından yetkili altyapı sağlandığında dokuz ortamlı CI matrisini ve (ayrı yetkiyle) canlı sağlayıcı/ödeme kabulünü çalıştırmak.


