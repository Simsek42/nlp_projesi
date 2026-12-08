import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH = "./watsons_bert_model_v2"
TEMPERATURE = 4.5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device)
model.eval()


def explain_sentence(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    # BERT embedding katmanını alıyoruz
    embeddings_layer = model.bert.embeddings.word_embeddings
    input_embeds = embeddings_layer(input_ids).detach()
    baseline_embeds = torch.zeros_like(input_embeds)

    with torch.no_grad():
        raw_logits = model(inputs_embeds=input_embeds, attention_mask=attention_mask).logits
        probs = F.softmax(raw_logits / TEMPERATURE, dim=-1)[0]
        pred_idx = torch.argmax(probs).item()
        conf = round(probs[pred_idx].item() * 100, 2)

    # Hedef sınıf (pred_idx) için Integrated Gradients hesapla
    def forward_func(embeds):
        return model(inputs_embeds=embeds, attention_mask=attention_mask).logits

    ig = IntegratedGradients(forward_func)
    attributions, _ = ig.attribute(
        inputs=input_embeds,
        baselines=baseline_embeds,
        target=pred_idx,
        n_steps=32,
        return_convergence_delta=True,
    )

    # Her token için toplam atıf skoru (pozitif değer = seçilen sınıfı destekliyor)
    token_scores = attributions.sum(dim=-1).squeeze(0).detach().cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).detach().cpu().tolist())

    label_str = "OLUMLU" if pred_idx == 1 else "OLUMSUZ"
    print(f"\nMetin: {text}")
    print(f"Tahmin: {label_str} (Güven: %{conf})")
    print("Token Atıfları (+ = bu sınıfı destekler, - = ters yöne iter):")
    for tok, score in zip(tokens, token_scores):
        if tok not in ["[CLS]", "[SEP]", "[PAD]"]:
            print(f"  {tok:<16} -> {score:+.4f}")


pairs = [
    (
        "rujun dokusu çok güzeldi ama rujun ambalajındaki gösterilen renkle hiçbir alakası yoktu ve kötü kokuyordu",
        "rujun ambalajındaki gösterilen renkle hiçbir alakası yoktu ve kötü kokuyordu ama rujun dokusu çok güzeldi",
    ),
    (
        "parfüm vanilya gibi kokuyor kokusuna bayılacaksınız ve boyutuna göre fiyatı çok iyi ama kalıcılığı çok az",
        "kalıcılığı çok az ama parfüm vanilya gibi kokuyor kokusuna bayılacaksınız ve boyutuna göre fiyatı çok iyi",
    ),
]

for c1, c2 in pairs:
    print("=" * 80)
    explain_sentence(c1)
    explain_sentence(c2)