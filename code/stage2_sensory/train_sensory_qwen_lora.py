"""
LoRA fine-tune Qwen3-VL for SensoryArt gesture classification, crop+scene.
Balanced training file; higher LoRA rank for the 16-class task.
"""
import json, os, torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model

GCROPS     = "/home/woody/iwi5/iwi5380h/thesis/sensory_gesture_crops"
TRAIN_FILE = os.path.join(GCROPS, "train_sensory_scene.jsonl")
MODEL_ID   = "Qwen/Qwen3-VL-4B-Instruct"
OUT_DIR    = "/home/woody/iwi5/iwi5380h/thesis/sensory_gesture_crops/sensory_qwen_lora_adapter"

print("Loading model ...")
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_ID, dtype=torch.bfloat16, device_map="auto")
processor = AutoProcessor.from_pretrained(MODEL_ID, max_pixels=512*512)

lora = LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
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
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": r["instruction"]}]},
            {"role": "assistant", "content": [
                {"type": "text", "text": r["answer"]}]},
        ]
        texts.append(processor.apply_chat_template(messages, tokenize=False))
        images.append(img)
    inputs = processor(text=texts, images=images, padding=True, return_tensors="pt")
    labels = inputs["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100
    inputs["labels"] = labels
    return inputs

args = TrainingArguments(
    output_dir=OUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    learning_rate=1e-4,
    bf16=True,
    logging_steps=20,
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
print(f"SensoryArt gesture LoRA adapter saved to {OUT_DIR}")