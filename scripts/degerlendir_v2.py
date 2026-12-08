import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_YOLU = "./watsons_bert_model_v2"
TEST_DOSYASI = "test_v2.csv"
YORUM_SUTUNU = "Yorumlar"
ETIKET_SUTUNU = "Etiket"
TEMPERATURE = 4.5
GUVEN_ESIGI = 85.0


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(TEST_DOSYASI)[[YORUM_SUTUNU, ETIKET_SUTUNU]].dropna().copy()
    df[YORUM_SUTUNU] = df[YORUM_SUTUNU].astype(str)
    y_true = df[ETIKET_SUTUNU].astype(float).astype(int).values

    tokenizer = AutoTokenizer.from_pretrained(MODEL_YOLU)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_YOLU).to(device)
    model.eval()

    logits_list = []
    batch_size = 32

    with torch.no_grad():
        for i in range(0, len(df), batch_size):
            metinler = df[YORUM_SUTUNU].iloc[i : i + batch_size].tolist()
            enc = tokenizer(
                metinler,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            outputs = model(**enc)
            logits_list.append(outputs.logits.cpu().numpy())

    logits = np.vstack(logits_list)
    y_pred = np.argmax(logits, axis=-1)

    probs = softmax(logits / TEMPERATURE, axis=-1)
    guven_pct = np.max(probs, axis=-1) * 100.0

    dusuk_guven_mask = guven_pct < GUVEN_ESIGI
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Weighted F1: {f1_score(y_true, y_pred, average='weighted'):.4f}")
    print(f"Düşük güven (< %{GUVEN_ESIGI}) oranı: {dusuk_guven_mask.mean() * 100:.2f}% ({dusuk_guven_mask.sum()}/{len(df)})")
    print("\nConfusion Matrix [satır: gerçek, sütun: tahmin]:")
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Olumsuz (0)", "Olumlu (1)"], digits=4))


if __name__ == "__main__":
    main()