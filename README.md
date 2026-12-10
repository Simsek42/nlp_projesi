# [NLP Müşteri Yorum Analizi]

[Projem bir e -ticaret sitesindeki müşterilerin ürün hakkında yaptığı yorumları olumlu veya olumsuz olarak sınıflandırır. Nötr'e yakın yorumları olumluya daha yakınsa olumluya olumsuza daha yakınsa olumsuz gruba dahil eder İlerleyen aşamalarda projeye nötr sınıfını da ekleyebilirim.]

## Akış Şeması

![NLP Proje Akış Şeması](nlp.png)

## Özellikler

* **Veri Ön İşleme:** Metin temizleme, tokenizasyon, stop-word kaldırma ve normalizasyon adımları.
* **Modelleme / Analiz:** [Örn: Duygu analizi / Metin sınıflandırma / Varlık ismi tanıma (NER) / Özetleme].
* **Değerlendirme:** Accuracy, Precision, Recall ve F1-Score metrikleriyle performans ölçümü.

## Kullanılan Teknolojiler

* **Dil:** Python
* **NLP & Veri Kütüphaneleri:** [Örn: NLTK, spaCy, Transformers / Hugging Face, scikit-learn, pandas, NumPy]
* **Ortam:** [Örn: Jupyter Notebook / VS Code / Google Colab]

## Kurulum

Depoyu yerel makinenize klonlayın:

```bash
git clone [https://github.com/Simsek42/nlp_projesi.git](https://github.com/Simsek42/nlp_projesi.git)
cd nlp_projesi
## Klasör Yapısı

```text
nlp_yorum_projesi/
├── app/
│   ├── app.py
│   ├── main.py
│   └── main2.py
├── data/
│   ├── raw/                  # Ham veri dosyaları
│   ├── interim/              # Ön işleme ve temizleme ara CSV dosyaları
│   └── processed/            # Eğitim/test bölünmeleri (train_v2.csv, test_v2.csv, edge_case_tests.csv)
├── models/
│   ├── watsons_bert_model/   # Önceki model klasörü
│   ├── watsons_bert_model_v2/# Güncel fine-tune edilmiş BERT modeli
│   ├── tfidf_vectorizer.pkl
│   └── watsons_duygu_modeli.pkl
├── outputs/
│   ├── checkpoints_v2/       # v2 eğitim kontrol noktaları
│   └── watsons-bert-results/ # Önceki eğitim çıktıları ve kontrol noktaları
├── preprocessing/            # Metin temizleme, normalizasyon ve ön işleme scriptleri
├── scripts/                  # Eğitim, değerlendirme, uç durum ve XAI test scriptleri
├── Dockerfile
├── requirements.txt
└── README.md