import pandas as pd
from sklearn.model_selection import train_test_split

ANA_VERI_DOSYASI = "data/watsons_tokenikli.csv"      # 5.000'lik ana veri dosyan
EK_VERI_DOSYASI = "eğitim_eklenti_duzeltilmis.csv"       # Az önce düzenlediğin yeni veri dosyası
ETIKET_SUTUNU = "Etiket"

df_ana = pd.read_csv(ANA_VERI_DOSYASI)
df_ek = pd.read_csv(EK_VERI_DOSYASI)

# 1. Ana veriyi %80 train / %20 test olarak sınıf dengeli (stratify) böl
train_ana, test_df = train_test_split(
    df_ana,
    test_size=0.20,
    stratify=df_ana[ETIKET_SUTUNU],
    random_state=42,
)

# 2. Yeni eklenen verilerin tamamını eğitim setine ekle ve karıştır
train_df = pd.concat([train_ana, df_ek], ignore_index=True).sample(
    frac=1.0, random_state=42
).reset_index(drop=True)

print("Train dağılımı:\n", train_df[ETIKET_SUTUNU].value_counts())
print("\nTest dağılımı:\n", test_df[ETIKET_SUTUNU].value_counts())

train_df.to_csv("train_v2.csv", index=False, encoding="utf-8-sig")
test_df.to_csv("test_v2.csv", index=False, encoding="utf-8-sig")