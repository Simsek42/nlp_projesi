import pandas as pd

TRAIN_DOSYASI = "train_v2.csv"
TEST_DOSYASI = "test_v2.csv"
YORUM_SUTUNU = "Yorumlar"
ETIKET_SUTUNU = "Etiket"

train_df = pd.read_csv(TRAIN_DOSYASI)
test_df = pd.read_csv(TEST_DOSYASI)

for ad, df in [("TRAIN", train_df), ("TEST", test_df)]:
    print(f"=== {ad} KONTROL ({len(df)} satır) ===")
    print("Sütunlar:", list(df.columns))
    print("Eksik değer sayıları:\n", df[[YORUM_SUTUNU, ETIKET_SUTUNU]].isna().sum())

    # Boş veya sadece boşluktan oluşan yorum var mı?
    bos_yorum = df[YORUM_SUTUNU].fillna("").astype(str).str.strip().eq("").sum()
    print("Boş yorum sayısı:", bos_yorum)

    # Etiket dağılımı ve veri tipi
    print("Etiket dağılımı:\n", df[ETIKET_SUTUNU].value_counts(dropna=False))
    print("Etiket dtype:", df[ETIKET_SUTUNU].dtype)
    print("-" * 40)