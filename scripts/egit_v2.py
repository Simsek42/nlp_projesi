import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

MODEL_ADI = "./watsons_bert_model"  # Kendi temel model adını yaz
CIKTI_KLASORU = "./watsons_bert_model_v2"
TRAIN_DOSYASI = "train_v2.csv"
TEST_DOSYASI = "test_v2.csv"
YORUM_SUTUNU = "Yorumlar"
ETIKET_SUTUNU = "Etiket"


def metrik_hesapla(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Çalışılan cihaz:", device)

    train_df = pd.read_csv(TRAIN_DOSYASI)[[YORUM_SUTUNU, ETIKET_SUTUNU]].dropna()
    test_df = pd.read_csv(TEST_DOSYASI)[[YORUM_SUTUNU, ETIKET_SUTUNU]].dropna()

    train_df[YORUM_SUTUNU] = train_df[YORUM_SUTUNU].astype(str)
    test_df[YORUM_SUTUNU] = test_df[YORUM_SUTUNU].astype(str)
    train_df["label"] = train_df[ETIKET_SUTUNU].astype(float).astype(int)
    test_df["label"] = test_df[ETIKET_SUTUNU].astype(float).astype(int)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ADI)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ADI, num_labels=2)

    train_ds = Dataset.from_pandas(train_df[[YORUM_SUTUNU, "label"]], preserve_index=False)
    test_ds = Dataset.from_pandas(test_df[[YORUM_SUTUNU, "label"]], preserve_index=False)

    def tokenize_fn(batch):
        return tokenizer(
            batch[YORUM_SUTUNU],
            padding="max_length",
            truncation=True,
            max_length=128,
        )

    train_ds = train_ds.map(tokenize_fn, batched=True)
    test_ds = test_ds.map(tokenize_fn, batched=True)

    args = TrainingArguments(
        output_dir="./checkpoints_v2",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        save_total_limit=2,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        processing_class=tokenizer,
        compute_metrics=metrik_hesapla,
    )

    trainer.train()

    sonuclar = trainer.evaluate()
    print("\nTest v2 Sonuçları:", sonuclar)

    model.save_pretrained(CIKTI_KLASORU)
    tokenizer.save_pretrained(CIKTI_KLASORU)
    print(f"Model ve tokenizer '{CIKTI_KLASORU}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()