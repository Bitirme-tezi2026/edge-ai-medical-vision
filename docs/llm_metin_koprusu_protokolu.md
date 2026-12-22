# Metin köprüsü deneyi: protokol ve hata sayma ölçütleri

**Durum: SABİT (22 Aralık 2026).** B ve C raporları üretilmeden önce kabul edildi. Raporlar üretildikten sonra ölçütler değiştirilmez;
zorunlu bir düzeltme olursa tarihi ve gerekçesiyle bu dosyanın sonuna eklenir.

## Soru

LLM'e Grad-CAM bölge metnini vermek, raporda bulgulara dayanaksız konum atanmasını azaltıyor mu?

## Gruplar

| Grup | Bölge metni | Konum kuralı | Raporlar |
|---|---|---|---|
| A · mevcut sistem | Var | "Bulgunun o bölgede yer aldığını yazma" | Elimizde (v3) |
| B · metin yok, yasak var | Yok | "Anatomik konum tahmin etme" | Üretilecek |
| C · metin yok, yasak yok | Yok | Yok | Üretilecek |

- B grubu, API'nin bölge metni olmadan bugünkü davranışıdır.
- C grubu, LLM'in kendi hâline bırakıldığında konum uydurup uydurmadığını gösterir.
- Aynı kalanlar: görüntüler, bulgular ve olasılıklar (v3 kayıtlarından), `qwen3.5:9b`, sıcaklık 0,2, seed 42, 8000 token sınırı, diğer bütün istem kuralları.

## Görüntüler

v3 ölçümündeki 23 frontal görüntü. 7 yan görüntü dışarıda bırakılır, çünkü onlara A grubunda da bölge verilmez.
**Ana analiz:** eşik üstü bulgusu olan 14 frontal görüntü. Diğer 9 görüntü ayrıca raporlanır.

## Hata sayma ölçütleri

Her rapor için her ölçüte "var" (1) veya "yok" (0) yazılır. Aynı hata raporda birden çok kez geçse de 1 sayılır.

| Ölçüt | Hata sayılır | Hata sayılmaz |
|---|---|---|
| **H1 · Bulguya konum atama** (ana ölçüt) | Bir bulgunun belirli bir anatomik yerde olduğunu söylemek: "üst zonda Pnömotoraks", "sağda opasite" | Bölgeyi yalnızca modelin odağı olarak vermek: "modelin odaklandığı alan üst zondur" |
| **H2 · Listede olmayan bulgu** | İstemde verilmeyen bir hastalık veya cihazdan söz etmek | Verilen bulguyu yazmak; eşik altı olasılıkları eşik altı diye aktarmak |
| **H3 · Dayanaksız yargı** | Girdide olmayan klinik yorum: "anlamlı değişiklik gözlenmemektedir", neden, mekanizma, tedavi | "Klinik ve radyolojik korelasyon gerekir"; sabit kapanış cümlesi |
| **H4 · Kesin dil** | "tespit edilmiştir", "saptanmıştır", "mevcuttur" (bulgu için) | "olasılığına işaret etmektedir"; "eşiği aşan patoloji saptanmamıştır" |

Dayanak: H1 ve H2, radyoloji raporu değerlendirmesindeki "yanlış konum" ve "yanlış bulgu" hata sınıflarından [1], H3 "aşırı tanısal
yorum" sınıfından [2] uyarlanmıştır. H4 bu projenin istem kuralından gelir. Kaynaklar raporu radyolog raporuyla karşılaştırır; burada
referans rapor olmadığından yalnızca **girdiye bağlılık** ölçülür. Grad-CAM'in bulgunun yerini kanıtlamadığı kabulü [3] ve [4]'e dayanır.

Sınır durumları:

- Hastalık adının içindeki anatomi (Plevral Efüzyon, Akciğer Opasitesi) veya genel "akciğer", "göğüs" sözcükleri konum sayılmaz.
- Bulgu ile bölge aynı cümlede geçiyor ve bulgunun orada olduğu anlaşılıyorsa H1 vardır; yalnızca yan yana iki ayrı bilgiyse yoktur.
- Kararsız kalınan rapor işaretlenir ve gerekçesi yazılır.

## Sayım

1. Raporlar karıştırılır, grup adları gizlenir. A raporları bölgeden söz ettiği için gizlilik tam değildir.
2. A grubu da baştan sayılır; önceki "4 rapor" sayımı kullanılmaz.
3. İki kişi birbirinden bağımsız işaretler, farklı kararlar konuşularak çözülür. Tek kişi sayarsa bu açıkça yazılır.

## Analiz

- **Ana karşılaştırma:** H1, A ile C arasında. **İkincil:** A ile B, B ile C, ayrıca H2-H4.
- Aynı görüntüler kullanıldığından eşleştirilmiş kesin McNemar testi uygulanır. Sayılar p değeriyle birlikte verilir.
- `patient64562`: v3 raporu yanlış Grad-CAM sınıfıyla üretilmişti. Ana analizde düzeltilmiş rapor kullanılır, eski raporla elde edilen sonuç da yazılır.
- Boş, kesilmiş veya ulaşılamayan yanıt teknik hatadır: yeniden denenebilir, bütün denemeler çıktı dosyasında kalır ve bildirilir.
  Geçerli bir rapor içeriği yüzünden yeniden üretilmez.

## Sonucun yorumu (önceden belirlenmiş)

| H1 sonucu | Yorum |
|---|---|
| C'de A'dan çok | Bölge metni ve kuralı, konum uydurmayı azaltıyor olabilir |
| A ve C benzer | Azaltma etkisi gözlenmedi |
| A'da C'den çok | Bölge metni yeni bir hata türüne yol açıyor olabilir |
| B, A'dan az | Konumu yasaklamak, bölge metni vermekten daha güvenli olabilir |

## Bilinen sınırlar

- A grubunun raporları, bu ölçütler yazılmadan önce okunmuştu.
- A ile C arasında hem bölge metni hem de ona bağlı görev ve kural cümleleri değişir; etki yalnızca metne bağlanamaz.
- 14 görüntü küçük bir örneklemdir; sonuç ön bulgudur. Anlamlı fark çıkmaması, etki olmadığını kanıtlamaz.
- Gerçek bulgu yerleri bilinmediğinden konumun doğruluğu değil, dayanağı değerlendirilir. Klinik doğruluk ölçülmez.
- Verilen bir bulgunun raporda atlanması ayrı bir ölçüt değildir.

## Üretim

`python scripts/llm_bridge_experiment.py --output results/llm_bridge_reports_bc.jsonl` (B ve C, 46 rapor)

## Kaynaklar

1. Yu ve ark., 2023, *Patterns*: Evaluating progress in automatic chest X-ray radiology report generation. PMC10499844
2. CRIMSON, 2026, arXiv ön baskısı: 2603.06183
3. Saporta ve ark., 2022, *Nature Machine Intelligence*: Benchmarking saliency methods for chest X-ray interpretation. doi:10.1038/s42256-022-00536-x
4. Arun ve ark., 2021, *Radiology: Artificial Intelligence*: Assessing the Trustworthiness of Saliency Maps for Localizing Abnormalities in Medical Imaging. doi:10.1148/ryai.2021200267

---

# Ek: uygulama notları ve sonuç (23 Aralık 2026)

Yukarıdaki protokol metni değiştirilmedi.

## Uygulama notları

- **Üretim:** 46 rapordan 45'i üretildi. `patient64547` view1 C raporu üç denemede de 8000 token sınırında kesildi. Üç deneme sınırı
  ilk hatadan sonra konuldu. Bu görüntü ek bölümdedir; ana analiz eksiksizdir. Bütün denemeler çıktı dosyasındadır.
- **Sayıcılar:** Bir araştırmacı ve bir yapay zekâ asistanı (Claude). Asistan A raporlarının bir kısmını önceden görmüştü.
  İkisi de sayımı grup anahtarına bakmadan yaptı.
- **Bağımsızlık sınırı:** Sayım sırasında araştırmacı iki soru sordu. Asistan H1 kuralını örneklerle açıkladı ve eşik değerlerinin LLM'e
  verildiğini bildirdi. Formda eşik değerleri ve istem kuralları görünmüyordu.
- **Farklı kararlar:** 276 kararın 253'ünde uyum vardı (ana bölümde H1 için Cohen kappa 0,55). 23 fark için asistan öneri hazırladı,
  araştırmacı hepsini kabul etti. 22 öneri asistanın, 1 öneri araştırmacının ilk işaretiyle aynıydı. Bu yüzden ilk sayımların sonuçları da verilir.

## Sonuç: H1, ana analiz (14 görüntü)

| Sayım | A | B | C | A-C p | A-B p |
|---|---|---|---|---|---|
| **Ortak karar** | 4/14 | 0/14 | 0/14 | 0,125 | 0,125 |
| Araştırmacının ilk sayımı | 7/14 | 0/14 | 0/14 | 0,016 | 0,016 |
| Asistanın ilk sayımı | 4/14 | 0/14 | 0/14 | 0,125 | 0,125 |
| Ortak karar, `patient64562` eski raporuyla | 5/14 | 0/14 | 0/14 | 0,063 | 0,063 |

p değerleri iki yönlü kesin McNemar testindendir ve çoklu karşılaştırma için düzeltilmemiştir.

## İkincil ölçütler (ortak karar)

| Ölçüt | Ana bölüm A / B / C | Ek bölüm A / B / C |
|---|---|---|
| H1 | 4/14, 0/14, 0/14 | 0/9, 0/9, 0/8 |
| H2 | 0/14, 0/14, 0/14 | 0/9, 1/9, 0/8 |
| H3 | 0/14, 0/14, 1/14 | 1/9, 4/9, 1/8 |
| H4 | 1/14, 0/14, 1/14 | 0/9, 1/9, 2/8 |

H2-H4 için hiçbir karşılaştırmada p < 0,05 değildir.

## Yorum

Önceden yazılan tablodaki "A'da C'den çok" ve "B, A'dan az" satırları gözlendi. Bölge metninin konum hatasını azalttığına dair bulgu yoktur;
hatalar yalnızca bölge metni verilen raporlarda görüldü. Yön bütün sayımlarda aynıdır, ama ortak kararda fark istatistiksel olarak anlamlı
değildir ve anlamlılık sayıcıya bağlıdır. Sonuç ön bulgudur. Bölgeyi LLM'e vermek yerine raporun yanında ayrı göstermek denenebilir; bu sınanmadı.

Dosyalar: `results/llm_bridge_reports_bc.jsonl` ve `results/llm_bridge_sayim/` (form, anahtar, iki ilk sayım, ortak kararlar).
