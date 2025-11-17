import os
import torch
import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

# -------------------------------
# 1. GPU CHECK
# -------------------------------
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("No GPU detected — training will be slow.")

# -------------------------------
# 2. LOAD DATASET (GoEmotions)
# -------------------------------
print("\nLoading GoEmotions dataset...")
dataset = load_dataset("go_emotions")
label_names = dataset["train"].features["labels"].feature.names

# -------------------------------
# 3. SHANTIFY EMOTION MAPPING (6 labels)
# -------------------------------
emotion_map = {
    "joy": "happy",
    "optimism": "happy",
    "love": "happy",

    "sadness": "sad",
    "disappointment": "sad",
    "grief": "sad",
    "remorse": "sad",

    "anger": "angry",
    "annoyance": "angry",

    "fear": "anxious",
    "nervousness": "anxious",

    "disgust": "stressed",
    "embarrassment": "stressed",
    "confusion": "stressed",

    "neutral": "neutral",
    "curiosity": "neutral",
    "realization": "neutral",
    "approval": "neutral",
}


def map_label(example):
    mapped = []
    for label_id in example["labels"]:
        raw = label_names[label_id]
        if raw in emotion_map:
            mapped.append(emotion_map[raw])
    example["emotion"] = mapped[0] if mapped else "neutral"
    return example


print("Mapping labels to Shantify categories...")
mapped_ds = dataset.map(map_label)

# -------------------------------
# 4. ENCODE LABELS
# -------------------------------
unique_emotions = sorted(list(set(mapped_ds["train"]["emotion"])))
label2id = {e: i for i, e in enumerate(unique_emotions)}
id2label = {i: e for e, i in label2id.items()}

print("\nEmotion labels used:", unique_emotions)


def encode_label(example):
    example["label"] = label2id[example["emotion"]]
    return example


encoded_ds = mapped_ds.map(encode_label)

# -------------------------------
# 5. TOKENIZER
# -------------------------------
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
MAX_LEN = 128


def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=MAX_LEN)


print("Tokenizing dataset...")
encoded_ds = encoded_ds.map(tokenize, batched=True)
encoded_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

# -------------------------------
# 6. MODEL
# -------------------------------
print("\nLoading DistilBERT model...")
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(unique_emotions),
    id2label=id2label,
    label2id=label2id
)

# -------------------------------
# 7. METRICS
# -------------------------------
def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    return {
        "accuracy": accuracy_score(p.label_ids, preds),
        "f1": f1_score(p.label_ids, preds, average="weighted")
    }

# -------------------------------
# 8. TRAINING ARGUMENTS (Optimized for RTX 3050)
# -------------------------------
training_args = TrainingArguments(
    output_dir="shantify-emotion-model",
   eval_strategy="epoch",

    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    learning_rate=3e-5,
    per_device_train_batch_size=4,   # safe for 4GB VRAM
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=2,   # effective batch size = 8
    num_train_epochs=4,
    fp16=True,                       # mixed precision
    dataloader_num_workers=0,
    weight_decay=0.01,
    warmup_ratio=0.06,
    logging_dir="./logs",
    save_total_limit=2,
)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# -------------------------------
# 9. TRAINER
# -------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_ds["train"],
    eval_dataset=encoded_ds["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# -------------------------------
# 10. TRAIN MODEL
# -------------------------------
print("\nStarting training...")
trainer.train()

# -------------------------------
# 11. SAVE MODEL
# -------------------------------
print("\nSaving model...")
trainer.save_model("shantify-emotion-model")
tokenizer.save_pretrained("shantify-emotion-model")

print("\n Training completed successfully!")
print("Model saved in: shantify-emotion-model/")
