import streamlit as st
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import torch.nn.functional as F

# Nötr/kararsız yorumlardaki güven oranını yumuşatmak için sıcaklık katsayısı
TEMPERATURE = 4.5

# Bu değerin altındaki güven oranlarında ikinci aşama uyarı gösterilir
GUVEN_ESIGI = 85.0

# Sayfa yapılandırması
st.set_page_config(
    page_title="Watsons BERT Duygu Analizi",
    page_icon="🛍️",
    layout="centered"
)

# Eğittiğimiz BERT modelini ve tokenizer'ı önbelleğe alarak yüklüyoruz
@st.cache_resource
def model_ve_tokenizer_yukle():
    model_path ="./watsons_bert_model_v2"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    return model, tokenizer

with st.spinner("Yapay zeka modeli yükleniyor, lütfen bekleyin..."):
    model, tokenizer = model_ve_tokenizer_yukle()

# Arayüz Tasarımı
st.title("🛍️ Watsons E-Ticaret Yorumları BERT Duygu Analizi")
st.write("Bu uygulama, fine-tune edilmiş **Türkçe BERT** modeli kullanarak Watsons ürün yorumlarının duygu durumunu **%98 doğrulukla** analiz eder.")

st.markdown("---")

# Kullanıcıdan metin alma kutusu
yorum_input = st.text_area(
    "💬 Analiz edilmesini istediğiniz Watsons ürün yorumunu yazın:",
    placeholder="Örn: Kargo inanılmaz hızlıydı ve ürünün paketlenmesi harikaydı, bayıldım!",
    height=130
)

# Analiz Butonu
if st.button("BERT ile Duygu Analizini Çalıştır 🚀", type="primary"):
    if not yorum_input.strip():
        st.warning("⚠️ Lütfen boş bir yorum girmeyin!")
    else:
        with st.spinner("Yapay zeka yorumu inceliyor..."):
            # 1. Tokenize etme
            inputs = tokenizer(yorum_input, return_tensors="pt", truncation=True, padding=True, max_length=128)
            
            # 2. Model tahmini
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                scaled_logits = logits / TEMPERATURE
                
            # 3. Olasılık ve skor hesaplama
            probabilities = F.softmax(scaled_logits, dim=-1)
            tahmin_idx = torch.argmax(probabilities, dim=-1).item()
            guven_skoru = probabilities[0][tahmin_idx].item()
            
        # 4. Sonucu şık bir şekilde ekrana yazdırma (İki Aşamalı Sunum)
        guven_yuzde = round(guven_skoru * 100, 2)
        st.markdown("### 📊 Analiz Sonucu:")
        
        # 1. Aşama: Ana duygu sınıfı ve kalibre edilmiş güven oranı
        if tahmin_idx == 1:
            st.success(f"**Ana Sınıf: OLUMLU 😊** (Model Güven Oranı: %{guven_yuzde})")
        else:
            st.error(f"**Ana Sınıf: OLUMSUZ 😞** (Model Güven Oranı: %{guven_yuzde})")
            
        # 2. Aşama: Güven eşiğine göre karar netliği bilgisi
        if guven_yuzde < GUVEN_ESIGI:
            st.warning(
                f"⚖️ **Karar Netliği (Eşik: %{GUVEN_ESIGI} altı):** Güven oranı sınırın altında kaldı. "
                "Yorum nötr/karışık ifadeler veya cümle sırası/tekrar hassasiyeti taşıyor olabilir."
            )
        else:
            st.info(f"✅ **Karar Netliği (Eşik: %{GUVEN_ESIGI} ve üzeri):** Model bu sınıf için belirgin bir güven oluşturdu.")