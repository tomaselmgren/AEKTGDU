""" 
Author: Tomas Elmgren, tmelm@kth.se

This script trains a small pre-trained language model to answer "fill in the blank" / cloze-deletion style
questions, specifically to predict a missing value from a 3-tuple of correlating values.

"""

import os, random
import pandas as pd
from tqdm import tqdm
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    DataCollatorForLanguageModeling, Trainer, TrainingArguments, TrainerCallback
)
import torch

INPUT_CSV  = ""     
DELIM      = ","    # CSV delimiter depending on the input CSV
OUT_DIR    = ""

# Model & training params
MODEL_NAME = "distilgpt2"
EPOCHS     = 10
BATCH_SIZE = 4         
LR         = 5e-5
MAX_LEN    = 256
SPLIT_RATIO = (0.8, 0.1, 0.1)
MASK_CHOICES = ["FR", "DP", "PV"]

# Toggles for using GPU in Colab
device = "cuda" if torch.cuda.is_available() else "cpu"
use_fp16 = torch.cuda.is_available()  # enable fp16 only on GPU
print("Device:", device)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"

# Load and clean data
df = pd.read_csv(INPUT_CSV, delimiter=DELIM)
df = df.dropna(subset=["FR","DP","PV"])
df = df[(df["FR"].str.strip()!="") & (df["DP"].str.strip()!="") & (df["PV"].str.strip()!="")].reset_index(drop=True)

# Build cloze examples
def make_example(fr, dp, pv, slot):
    def show(x, name): return x if slot != name else "<blank>"
    prompt = (
        "### Task\n"
        "Fill in the missing item in the triple (FR, DP, PV).\n\n"
        "### Known\n"
        f"FR: {show(fr,'FR')}\n"
        f"DP: {show(dp,'DP')}\n"
        f"PV: {show(pv,'PV')}\n\n"
        "### Question\n"
        f"Predict the missing {slot}.\n\n"
        "### Answer\n"
    )
    target = {"FR": fr, "DP": dp, "PV": pv}[slot]
    return {"prompt": prompt, "target": target, "slot": slot}

examples = []
for _, r in tqdm(df.iterrows(), total=len(df), desc="Building examples"):
    fr, dp, pv = r["FR"].strip(), r["DP"].strip(), r["PV"].strip()
    slot = random.choice(MASK_CHOICES)
    examples.append(make_example(fr, dp, pv, slot))
random.shuffle(examples)

# Split dataset
n = len(examples)
n_train = int(SPLIT_RATIO[0] * n)
n_val   = int(SPLIT_RATIO[1] * n)
train, val, test = examples[:n_train], examples[n_train:n_train+n_val], examples[n_train+n_val:]

ds = DatasetDict({
    "train": Dataset.from_list(train),
    "validation": Dataset.from_list(val),
    "test": Dataset.from_list(test),
})

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def tokenize_fn(row):
    full_text = row["prompt"] + row["target"]
    enc = tokenizer(
        full_text,
        truncation=True,
        max_length=MAX_LEN,
        padding="max_length",
        return_attention_mask=True,
    )
    labels = enc["input_ids"].copy()

    # compute prompt length (no special tokens) to mask out prompt in loss
    prompt_ids = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
    prompt_len = len(prompt_ids)

    # ignore prompt tokens in loss
    for i in range(min(prompt_len, len(labels))):
        labels[i] = -100

    enc["labels"] = labels
    return enc

class PrintLossCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        if "loss" in logs:
            print(
                f"[epoch {state.epoch:.2f} | step {state.global_step}] "
                f"loss = {logs['loss']:.4f}"
            )

ds_tok = ds.map(tokenize_fn, remove_columns=ds["train"].column_names, desc="Tokenizing")

# Model & trainer
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

args = TrainingArguments(
    output_dir=OUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=2,
    num_train_epochs=EPOCHS,
    learning_rate=LR,


    # very granular logging for plotting outputs
    logging_strategy="steps",       
    logging_steps=20,               
    logging_first_step=True,        
    logging_nan_inf_filter=True,    

    # evaluation 
    eval_strategy="epoch",    
    save_strategy="epoch",

    save_total_limit=2,             

    fp16=use_fp16,
    bf16=False,

    run_name="cloze_distilgpt2_t4", 
    load_best_model_at_end=True
)

collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    args=args,
    data_collator=collator,
    train_dataset=ds_tok["train"],
    eval_dataset=ds_tok["validation"],
    callbacks=[PrintLossCallback()],
)

print("Training...")
trainer.train()

log_df = pd.DataFrame(trainer.state.log_history)
display(log_df.head())
log_df.to_csv(os.path.join(OUT_DIR, "log.csv"), index=False)

print("Saving...")
trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print("Saved to:", OUT_DIR)
