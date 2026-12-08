import re

GIRIS_DOSYASI = "eğitim_eklenti_noktalamasiz.csv"   # Önceki adımdan çıkan dosya
CIKIS_DOSYASI = "eğitim_eklenti_duzeltilmis.csv"   # Yazımı düzeltilmiş çıktı

# Her zaman küçük harf yazılmalı: {"hatali_kelime": "dogru_kelime"}
YAZIM_SOZLUGU = {
    "göndeilmiş": "gönderilmiş",
    "kokusunuda": "kokusunu da",
    "bilgibiz": "bilginiz",
    "cok": "çok",
    "urun": "ürün",
    "guzel": "güzel",
    "glos": "gloss",
    "malesef": "maalesef",
    "bi": "bir",
    "kucuk": "küçük",
    "4" : "dört",
}


def yazim_duzelt(metin: str, sozluk: dict) -> str:
    if not isinstance(metin, str) or not sozluk:
        return ""

    # Uzun anahtarların önce eşleşmesi için uzunluğa göre sıralıyoruz
    sirali_anahtarlar = sorted(sozluk.keys(), key=len, reverse=True)
    desen = re.compile(r"\b(" + "|".join(re.escape(k) for k in sirali_anahtarlar) + r")\b")

    temiz = desen.sub(lambda m: sozluk[m.group(0)], metin)
    return " ".join(temiz.split())


def main():
    with open(GIRIS_DOSYASI, "r", encoding="utf-8-sig") as f:
        satirlar = f.readlines()

    duzeltilmis_satirlar = []
    for satir in satirlar:
        duzeltilmis = yazim_duzelt(satir.strip(), YAZIM_SOZLUGU)
        if duzeltilmis:
            duzeltilmis_satirlar.append(duzeltilmis + "\n")

    with open(CIKIS_DOSYASI, "w", encoding="utf-8-sig") as f:
        f.writelines(duzeltilmis_satirlar)

    print(f"Tamamlandı: {len(duzeltilmis_satirlar)} satır '{CIKIS_DOSYASI}' dosyasına yazıldı.")


if __name__ == "__main__":
    main()