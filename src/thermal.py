"""Raspberry Pi 4 ısıl soğuma protokolü.

vcgencmd yalnızca Raspberry Pi'de bulunur. Bulunmayan sistemlerde (Windows, DGX Spark)
tüm fonksiyonlar hiçbir çıktı üretmeden döner. Yalnızca standart kütüphane kullanır;
torch import etmez.
"""
import re
import shutil
import subprocess
import time
from typing import Optional

COOLDOWN_THRESHOLD_C = 60.0
COOLDOWN_INTERVAL_S = 5
COOLDOWN_TIMEOUT_S = 120

# vcgencmd get_throttled bit anlamları
THROTTLE_BITS = {
    0: "düşük voltaj (under-voltage)",
    1: "ARM frekansı sınırlandı (arm freq capped)",
    2: "şu an kısıtlanıyor (throttled)",
    3: "yumuşak sıcaklık sınırı aktif (soft temp limit)",
    16: "geçmişte düşük voltaj yaşandı",
    17: "geçmişte ARM frekansı sınırlandı",
    18: "geçmişte kısıtlama yaşandı",
    19: "geçmişte yumuşak sıcaklık sınırına ulaşıldı",
}


def _vcgencmd_path() -> Optional[str]:
    return shutil.which("vcgencmd")


def vcgencmd_available() -> bool:
    return _vcgencmd_path() is not None


def _run_vcgencmd(arg: str) -> Optional[str]:
    path = _vcgencmd_path()
    if path is None:
        return None
    try:
        out = subprocess.run([path, arg], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def read_cpu_temp() -> Optional[float]:
    """'temp=48.3'C' çıktısını float'a çevirir; okunamazsa None döner."""
    text = _run_vcgencmd("measure_temp")
    if not text:
        return None
    match = re.search(r"temp=([\d.]+)", text)
    return float(match.group(1)) if match else None


def wait_for_cooldown(
    label: str,
    threshold: float = COOLDOWN_THRESHOLD_C,
    interval: float = COOLDOWN_INTERVAL_S,
    timeout: float = COOLDOWN_TIMEOUT_S,
) -> None:
    """CPU sıcaklığı eşiğin altına inene kadar bekler (en fazla `timeout` sn)."""
    start_temp = read_cpu_temp()
    if start_temp is None:
        return

    temp = start_temp
    waited = 0.0
    while temp >= threshold and waited < timeout:
        time.sleep(interval)
        waited += interval
        new_temp = read_cpu_temp()
        if new_temp is None:
            break
        temp = new_temp

    print(f"[Soğuma] {label} | başlangıç {start_temp:.1f}°C -> bitiş {temp:.1f}°C ({waited:.0f} sn)")
    if temp >= threshold:
        print(f"[Soğuma] UYARI: {timeout:.0f} sn içinde {threshold:.0f}°C altına inilemedi, teste devam ediliyor.")


def report_throttled() -> None:
    """vcgencmd get_throttled çıktısını raporlar; vcgencmd yoksa sessizce döner."""
    text = _run_vcgencmd("get_throttled")
    if not text:
        return

    match = re.search(r"throttled=(0x[0-9a-fA-F]+)", text)
    if not match:
        print(f"[Throttling] Ayrıştırılamayan çıktı: {text}")
        return

    value = int(match.group(1), 16)
    if value == 0:
        print(f"[Throttling] {text} -> throttling yok (0x0)")
        return

    print(f"[Throttling] {text} -> UYARI: 0x0 değil, ölçümler kısıtlamadan etkilenmiş olabilir!")
    for bit, meaning in THROTTLE_BITS.items():
        if value & (1 << bit):
            print(f"    bit {bit}: {meaning}")
