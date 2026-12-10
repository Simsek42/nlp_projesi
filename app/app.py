import re
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_YOLU = BASE_DIR / "models" / "watsons_bert_model_v2"
TEMPERATURE = 4.5
GUVEN_ESIGI = 85.0
ETIKET_MAP = {0: "OLUMSUZ", 1: "OLUMLU"}


def tekrar_temizle(metin: str) -> tuple[str, bool]:
    """Ardışık tekrarlanan tam metni veya cümleleri sadeleştirir."""
    temiz = re.sub(r"\s+", " ", metin).strip()
    if not temiz:
        return "", False

    tekrar_var_mi = False

    # 1. Metnin tamamı ard arda tekrar ediyorsa (örn: "A B A B")
    yarim = len(temiz) // 2
    for offset in range(-15, 16):
        idx = yarim + offset
        if 0 < idx < len(temiz):
            parca1 = temiz[:idx].strip()
            parca2 = temiz[idx:].strip()
            if parca1 and parca1.lower() == parca2.lower():
                temiz = parca1
                tekrar_var_mi = True
                break

    # 2. Cümleler bazında ardışık tekrarları temizle
    cumleler = [c.strip() for c in re.split(r"(?<=[.!?])\s+", temiz) if c.strip()]
    if len(cumleler) > 1:
        tekil_cumleler = []
        for c in cumleler:
            if tekil_cumleler and tekil_cumleler[-1].lower() == c.lower():
                tekrar_var_mi = True
                continue
            tekil_cumleler.append(c)
        temiz = " ".join(tekil_cumleler)

    return temiz, tekrar_var_mi


@st.cache_resource
def model_yukle():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_YOLU)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_YOLU).to(device)
    model.eval()
    return tokenizer, model, device


def duygu_analiz_et(metin: str, tokenizer, model, device: str):
    temiz_metin, tekrar_var_mi = tekrar_temizle(metin)
    if not temiz_metin:
        return None

    enc = tokenizer(
        temiz_metin,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        logits = model(**enc).logits.cpu().numpy()[0]

    probs = softmax(logits / TEMPERATURE, axis=-1)
    baskin_idx = int(np.argmax(probs))
    baskin_sinif = ETIKET_MAP[baskin_idx]
    guven_pct = float(probs[baskin_idx] * 100.0)
    kararsiz_mi = guven_pct < GUVEN_ESIGI

    return {
        "temiz_metin": temiz_metin,
        "tekrar_var_mi": tekrar_var_mi,
        "baskin_sinif": baskin_sinif,
        "guven_pct": guven_pct,
        "kararsiz_mi": kararsiz_mi,
        "olumsuz_pct": float(probs[0] * 100.0),
        "olumlu_pct": float(probs[1] * 100.0),
    }


def sonuc_goster(sonuc: dict):
    st.subheader("📊 Analiz Sonucu")

    if sonuc["tekrar_var_mi"]:
        st.info(
            f"Ardışık tekrar algılandı ve sadeleştirildi. Analiz edilen metin: *\"{sonuc['temiz_metin']}\"* "
            "(Aynı ifadeyi tekrarlamak yerine tek bir kez yazman en sağlıklı sonucu verir.)"
        )

    if sonuc["kararsiz_mi"]:
        st.warning(
            f"**Karar: KARARSIZ / DÜŞÜK GÜVEN** — En yüksek güven **%{sonuc['guven_pct']:.2f}** "
            f"(Eşik: **%{GUVEN_ESIGI:.1f}**). Baskın eğilim: **{sonuc['baskin_sinif']}**"
        )
        st.caption(
            "Yorum hem olumlu hem olumsuz ifadeler barındırıyor, nötr/karışık bir ton taşıyor "
            "veya cümle sıralamasına göre sınırda kalıyor olabilir."
        )
    else:
        if sonuc["baskin_sinif"] == "OLUMLU":
            st.success(f"**Ana Sınıf: OLUMLU 😊** (Model Güven Oranı: **%{sonuc['guven_pct']:.2f}**)")
        else:
            st.error(f"**Ana Sınıf: OLUMSUZ 🙁** (Model Güven Oranı: **%{sonuc['guven_pct']:.2f}**)")

    col1, col2 = st.columns(2)
    col1.metric("Olumsuz Olasılığı", f"%{sonuc['olumsuz_pct']:.2f}")
    col2.metric("Olumlu Olasılığı", f"%{sonuc['olumlu_pct']:.2f}")