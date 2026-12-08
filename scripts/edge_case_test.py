import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH = "./watsons_bert_model_v2"
CSV_PATH = "edge_case_tests.csv"  # Dosyayı nereye koyduysan yolunu ona göre güncelle
TEMPERATURE = 4.5  # app.py ile aynı tut ki kıyaslaması kolay olsun

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

df = pd.read_csv(CSV_PATH)
sonuclar = []

for _, row in df.iterrows():
    metin = str(row["yorum_metni"])
    inputs = tokenizer(metin, return_tensors="pt", truncation=True, padding=True, max_length=128)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits / TEMPERATURE, dim=-1)[0]

    tahmin_idx = torch.argmax(probs).item()
    guven = round(probs[tahmin_idx].item() * 100, 2)
    tahmin_etiket = "olumlu" if tahmin_idx == 1 else "olumsuz"

    sonuclar.append({
        "kategori": row["kategori"],
        "beklenen": row["beklenen_yon"],
        "tahmin": tahmin_etiket,
        "guven_%": guven,
        "yorum": metin[:55] + ("..." if len(metin) > 55 else "")
    })

rapor_df = pd.DataFrame(sonuclar)
print(rapor_df.to_string(index=False))