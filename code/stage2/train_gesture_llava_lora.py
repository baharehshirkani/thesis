"""
LoRA fine-tune LLaVA-1.6 for gesture (action) classification, crop + scene.
Small dataset (230 examples, 2 classes) -> more epochs, watched for overfit.
"""
import json, os, torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (LlavaNextForConditionalGeneration, LlavaNextProcessor,
                          TrainingArguments, Trainer)
from peft import LoraConfig, get_peft_model

GCROPS     = "/home/woody/iwi5/iwi5380h/thesis/stage2_gesture_crops"
TRAIN_FILE = os.path.join(GCROPS, "train_gesture_scene.jsonl")
MODEL_ID   = "llava-hf/llava-v1.6-mistral-7b-hf"
OUT_DIR    = "/home/woody/iwi5/iwi5380h/thesis/stage2_gesture_crops/gesture_llava_lora_adapter"

print("Loading model ...")
model = LlavaNextForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="auto")
processor = LlavaNextProcessor.from_pretrained(MODEL_ID)

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora)
model.enable_input_require_grads()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = False
model.print_trainable_parameters()

class CropDataset(Dataset):
    def __init__(self, path):
        self.rows = [json.loads(l) for l in open(path)]
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        return self.rows[i]

def collate(batch):
    texts, images = [], []
    for r in batch:
        img = Image.open(r["image"]).convert("RGB")
        text = f"[INST] <image>\n{r['instruction']} [/INST] {r['answer']}</s>"
        texts.append(text)
        images.append(img)
    inputs = processor(images=images, text=texts, padding=True, return_tensors="pt")
    labels = inputs["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100
    inputs["labels"] = labels
    return inputs

args = TrainingArguments(
    output_dir=OUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=5,               # small data -> a few epochs
    learning_rate=1e-4,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    report_to="none",
    remove_unused_columns=False,
    dataloader_num_workers=4,
)

trainer = Trainer(
    model=model, args=args,
    train_dataset=CropDataset(TRAIN_FILE),
    data_collator=collate,
)
trainer.train()
model.save_pretrained(OUT_DIR)
processor.save_pretrained(OUT_DIR)
print(f"Gesture LoRA adapter saved to {OUT_DIR}")