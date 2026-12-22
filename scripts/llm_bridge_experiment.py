"""Metin köprüsü deneyi: v3 bulgularıyla, bölge metni OLMADAN iki rapor grubu üretir.

  B: bölge metni yok, "anatomik konum tahmin etme" kuralı var (API'nin bölge metni olmadan bugünkü istemi)
  C: bölge metni yok, konum kuralı da yok
A grubu (bölge metni var) v3 kayıtlarında hazırdır. Protokol: docs/llm_metin_koprusu_protokolu.md

Bulgular v3 kayıtlarından okunur; sınıflandırma modeli, Grad-CAM ve FastAPI çalıştırılmaz. LLM isteği api/api.py ile
aynıdır (sistem mesajı, sıcaklık 0.2, seed, token sınırı). Her deneme çıktı dosyasının sonuna hemen eklenir. Betik
yarıda kalırsa aynı komut yalnızca geçerli raporu olmayanları dener; geçerli bir rapor yeniden üretilmez.

Kullanım:
  python scripts/llm_bridge_experiment.py --output results/llm_bridge_reports_bc.jsonl
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.clinical_prompt import LLM_SYSTEM_MESSAGE, build_clinical_prompt  # noqa: E402

LOCATION_RULE = "Odak bölgesi bilgisi verilmemiştir; anatomik konum tahmin etme."
MAX_CONSECUTIVE_FAILURES = 3


def build_prompts(result: dict) -> dict[str, str]:
    """Bir v3 kaydından B ve C istemlerini kurar; aralarındaki tek fark LOCATION_RULE satırıdır."""
    ranked = sorted(({"class": c, **v} for c, v in result["predictions"].items() if c != "No Finding"),
                    key=lambda x: x["probability"], reverse=True)
    prompt_b = build_clinical_prompt(result["detected_findings"], ranked, None)
    head, rules_text = prompt_b.split("KURALLAR:\n")
    rules = [re.sub(r"^\d+\. ", "", line) for line in rules_text.split("\n")]
    if rules.count(LOCATION_RULE) != 1:
        raise ValueError("Konum kuralı istemde tam olarak bir kez bulunamadı; src/clinical_prompt.py değişmiş olabilir.")
    rules.remove(LOCATION_RULE)
    prompt_c = head + "KURALLAR:\n" + "\n".join(f"{i}. {rule}" for i, rule in enumerate(rules, start=1))
    return {"B": prompt_b, "C": prompt_c}


def call_llm(prompt: str, cfg: dict) -> dict:
    payload = json.dumps({
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": LLM_SYSTEM_MESSAGE},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "seed": cfg["seed"],
        "max_tokens": cfg["max_tokens"],
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if cfg["api_key"]:
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    t0 = time.perf_counter()
    out = {"status": "unavailable", "summary": "", "error": None}
    try:
        req = urllib.request.Request(cfg["url"], data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=cfg["timeout"]) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choice = body["choices"][0]
        text = (choice["message"].get("content") or "").strip()
        out["finish_reason"], out["usage"] = choice.get("finish_reason"), body.get("usage")
        if out["finish_reason"] == "length":
            out["error"] = "token sınırında kesildi"
        elif not text:
            out["error"] = "boş rapor"
        else:
            out.update(status="ok", summary=text)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return out


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate LLM reports without the Grad-CAM zone text (groups B and C)")
    parser.add_argument("--source", default=os.path.join("results", "dgxspark_llm_responses_v3.jsonl"))
    parser.add_argument("--output", required=True, help="JSONL; existing valid reports are kept, never regenerated")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N images (trial run; use another --output)")
    args = parser.parse_args()
    cfg = {
        "url": os.getenv("LLM_API_URL", "http://localhost:11434/v1/chat/completions"),
        "model": os.getenv("LLM_MODEL_NAME", "qwen3.5:9b"),
        "api_key": os.getenv("LLM_API_KEY", ""),
        "timeout": float(os.getenv("LLM_TIMEOUT_S", "300")),
        "seed": int(os.getenv("LLM_SEED", "42")),
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "8000")),
    }

    images = [r for r in read_jsonl(args.source) if r["result"]["view"] == "frontal"]
    if args.limit:
        images = images[:args.limit]
    # B ve C aynı görüntü için arka arkaya üretilir: sunucudaki değişimler iki grubu benzer etkiler
    jobs = [(r["image"], group, prompt) for r in images for group, prompt in build_prompts(r["result"]).items()]
    done = set()
    if os.path.exists(args.output):
        done = {(r["image"], r["group"]) for r in read_jsonl(args.output) if r["status"] == "ok"}
    todo = [j for j in jobs if (j[0], j[1]) not in done]
    print(f"Model: {cfg['model']} | {len(images)} görüntü | {len(jobs)} rapor, {len(jobs) - len(todo)} hazır, {len(todo)} üretilecek")

    failures = consecutive = 0
    with open(args.output, "a", encoding="utf-8") as f:
        for i, (image, group, prompt) in enumerate(todo, start=1):
            res = call_llm(prompt, cfg)
            row = {"image": image, "group": group, "model": cfg["model"], "seed": cfg["seed"],
                   "max_tokens": cfg["max_tokens"], "prompt": prompt, **res}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            ok = res["status"] == "ok"
            failures += not ok
            consecutive = 0 if ok else consecutive + 1
            print(f"[{i}/{len(todo)}] {group} {image} | {res['latency_ms'] / 1000:.1f} sn | "
                  f"{'ok, ' + str(len(res['summary'])) + ' karakter' if ok else 'BAŞARISIZ: ' + str(res['error'])}", flush=True)
            if consecutive >= MAX_CONSECUTIVE_FAILURES:
                print(f"DURDU: art arda {consecutive} istek başarısız. LLM servisini kontrol edip aynı komutu yeniden çalıştırın.")
                return 1
    print(f"TAMAMLANDI: {len(jobs) - failures}/{len(jobs)} geçerli rapor -> {args.output}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
