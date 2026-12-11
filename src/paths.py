"""Veri seti kök dizini çözümleme (makineye özgü sabit yol içermez)."""
import os

DATA_ROOT_ENV = "CHEXPERT_DATA_ROOT"
DEFAULT_DATA_ROOT = "data"


def resolve_data_root(user_root: str = "") -> str:
    """Öncelik: --data-root > CHEXPERT_DATA_ROOT ortam değişkeni > ./data.

    Açıkça verilen bir yol yoksa sessizce başka bir köke düşmek yerine hata verilir; böylece
    cihazlar arasında farkında olmadan farklı görüntü kümeleri kullanılmaz.
    """
    if user_root:
        if not os.path.exists(user_root):
            raise FileNotFoundError(f"--data-root bulunamadı: {user_root}")
        return user_root
    env_root = os.getenv(DATA_ROOT_ENV, "")
    if env_root:
        if not os.path.exists(env_root):
            raise FileNotFoundError(f"{DATA_ROOT_ENV} bulunamadı: {env_root}")
        return env_root
    return DEFAULT_DATA_ROOT
