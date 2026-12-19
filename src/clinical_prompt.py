"""LLM 'Klinik Değerlendirme' istemi (API ve rapor doğrulayıcı ortak kullanır; ağır bağımlılık yok)."""
from typing import Optional

# Eşik üstü bulgu yoksa LLM'e verilecek en yüksek olasılıklı eşik altı bulgu sayısı
FALLBACK_TOP_K = 3

# LLM'in terimleri kendisi çevirip yanlış yazmaması için istemde İngilizce adla birlikte verilir
TURKISH_CLASS_NAMES = {
    "No Finding": "Bulgu Yok",
    "Enlarged Cardiomediastinum": "Genişlemiş Kardiyomediastinum",
    "Cardiomegaly": "Kardiyomegali",
    "Lung Opacity": "Akciğer Opasitesi",
    "Lung Lesion": "Akciğer Lezyonu",
    "Edema": "Ödem",
    "Consolidation": "Konsolidasyon",
    "Pneumonia": "Pnömoni",
    "Atelectasis": "Atelektazi",
    "Pneumothorax": "Pnömotoraks",
    "Pleural Effusion": "Plevral Efüzyon",
    "Pleural Other": "Diğer Plevral Bulgular",
    "Fracture": "Kırık",
    "Support Devices": "Destek Cihazları",
}

CLOSING_SENTENCE = "Bu değerlendirme, yapay zeka destekli bir ön değerlendirme olup uzman hekim tarafından doğrulanmalıdır."
LLM_SYSTEM_MESSAGE = (
    "Resmi Türkçe radyoloji dilinde, yalnızca verilen verilere dayanan tek paragraflık "
    "klinik değerlendirme yazan karar destek asistanısın."
)


def select_provided_findings(detected_findings: list[dict], top_findings: list[dict]) -> tuple[list[dict], bool]:
    """LLM'e verilecek bulgu listesi ve Durum A (eşik üstü var) bayrağı."""
    if detected_findings:
        return detected_findings, True
    return top_findings[:FALLBACK_TOP_K], False


def display_name(class_name: str) -> str:
    """'Atelectasis' -> 'Atelectasis (Atelektazi)'; bilinmeyen ad olduğu gibi döner."""
    turkish = TURKISH_CLASS_NAMES.get(class_name)
    return f"{class_name} ({turkish})" if turkish else class_name


def build_clinical_prompt(
    detected_findings: list[dict],
    top_findings: list[dict],
    gradcam_context: Optional[dict] = None,
) -> str:
    """LLM'e gönderilecek 'Klinik Değerlendirme' istemini oluşturur (yan etkisiz, çevrimdışı test edilebilir)."""
    has_region = bool(gradcam_context) and gradcam_context.get("region") is not None
    provided, case_a = select_provided_findings(detected_findings, top_findings)
    n = len(provided)

    # Durum A: en az bir bulgu eşiği aşıyor -> tüm eşik üstü bulgular verilir.
    # Durum B: hiçbir bulgu eşiği aşmıyor -> en yüksek olasılıklı FALLBACK_TOP_K eşik altı bulgu verilir.
    if case_a:
        status_label = "eşik üstü"
        list_header = f"Sana Optimal-F1 eşik değerini aşan {n} bulgu verilmiştir."
        task = (
            ("Görev: Modelin işaret ettiği bu bulguları olasılıklarıyla birlikte özetle" if n > 1
             else "Görev: Modelin işaret ettiği bu bulguyu olasılığıyla birlikte özetle")
            + (", Grad-CAM odak bölgesini modelin dikkat alanı olarak belirt" if has_region else "")
            + " ve klinik ve radyolojik korelasyon gerektiğini ifade et."
        )
    else:
        status_label = "eşik altı"
        list_header = (
            f"Hiçbir patoloji Optimal-F1 eşik değerini aşmamıştır; en yakın {n} olasılık aşağıdadır."
        )
        task = (
            "Görev: Eşik değerini aşan bir patoloji saptanmadığını açıkça belirt; eşik altı olasılıklara "
            "yalnızca kısaca değin ve bunları bulgu olarak sunma."
            + (" Grad-CAM odak bölgesinden hastalık tanısı çıkarma." if has_region else "")
        )

    def _threshold_text(item: dict) -> str:
        note = "" if item.get("calibrated", True) else " (kalibre edilmedi)"
        return f"eşik: {item['threshold']}{note}"

    findings_text = "\n".join(
        f"{i}. {display_name(item['class'])} (olasılık: %{item['percentage']}, {_threshold_text(item)}, {status_label})"
        for i, item in enumerate(provided, start=1)
    )

    lines = [
        "Aşağıdaki akciğer röntgeni yapay zeka çıktılarına dayanarak hekim için tek paragraflık bir "
        "klinik değerlendirme yaz.",
        "",
        list_header,
        findings_text,
    ]
    if has_region:
        lines += ["", f"Odak Bölgesi (Grad-CAM, {display_name(gradcam_context['disease'])}): {gradcam_context['region']}"]
    lines += ["", task, ""]

    rules = [
        "Çıktı, resmi Türkçe radyoloji dilinde 3 ila 4 cümlelik tek bir düz metin paragrafı olmalıdır; "
        "başlık, Markdown, madde işareti, selamlama veya giriş/kapanış dolgu cümlesi kullanma.",
        "Destek Cihazları (Support Devices) bir hastalık değildir; tüp, kateter veya hat gibi tıbbi cihaz "
        "varlığını ifade eder ve patoloji olarak yorumlanmamalıdır.",
        "Bulgu Yok (No Finding) patoloji yokluğunu ifade eder.",
        "Verilen listede olmayan hiçbir bulgu, semptom, tedavi önerisi, sayı veya sayısal değer uydurma.",
        "Hastalık mekanizması, olası neden veya fizyolojik açıklama yazma.",
        "Bulgu adlarını parantez içinde verilen Türkçe karşılıklarıyla, harfi harfine yaz.",
    ]
    if case_a:
        rules.append(f"{n} dışında hiçbir bulgu sayısı veya sıralama belirtme.")
    if has_region:
        rules.append(
            "Grad-CAM yalnızca modelin odaklandığı bölgeyi gösterir; bir bulguyu doğruladığını, kanıtladığını veya "
            "bulgunun o bölgede yer aldığını yazma."
        )
    else:
        rules.append("Odak bölgesi bilgisi verilmemiştir; anatomik konum tahmin etme.")
    rules += [
        "Kesin tanı koyma."
        + (" Bulgular için \"tespit edilmiştir\", \"saptanmıştır\" veya \"mevcuttur\" yazma; \"model, ... "
           "olasılığına işaret etmektedir\" gibi olasılık bildiren ifadeler kullan." if case_a else ""),
        f"Paragrafın son cümlesi tam olarak şu olmalıdır: \"{CLOSING_SENTENCE}\"",
    ]
    lines.append("KURALLAR:")
    lines += [f"{i}. {rule}" for i, rule in enumerate(rules, start=1)]
    return "\n".join(lines)
