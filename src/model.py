import pandas as pd
import numpy as np
import torch
import evaluate
from transformers import AutoTokenizer
from datasets import Dataset
from transformers import DataCollatorForSeq2Seq
from transformers import AutoModelForSeq2SeqLM, Seq2SeqTrainingArguments, Seq2SeqTrainer

print(torch.cuda.is_available())

MODEL_NAME = 'facebook/bart-base'

df = pd.read_csv('train.csv')
df_hg = Dataset.from_pandas(df)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def preprocess_function(dataset):
    return tokenizer(
        dataset['transliteration'],
        text_target=dataset['translation'],
        max_length=128,
        truncation=True
    )

tokenized = df_hg.map(preprocess_function, batched=True)

data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=MODEL_NAME)

metric = evaluate.load("sacrebleu")

def postprocess_text(preds, labels):
    preds = [pred.strip() for pred in preds]
    labels = [[label.strip()] for label in labels]

    return preds, labels

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    decoded_preds, decoded_labels = postprocess_text(decoded_preds, decoded_labels)

    result = metric.compute(predictions=decoded_preds, references=decoded_labels)
    result = {'bleu': result['score']}

    prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in preds]
    result['gen_len'] = np.mean(prediction_lens)
    result = {k: round(v, 4) for k, v in result.items()}
    return result

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
split = tokenized.train_test_split(test_size=0.1, seed=42)
train = split['train']
test = split['test']


training_args = Seq2SeqTrainingArguments(
    output_dir='model',
    eval_strategy='epoch',
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    weight_decay=0.01,
    save_total_limit=3,
    num_train_epochs=20,
    predict_with_generate=True,
    fp16=True,
    push_to_hub=False,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train,
    eval_dataset=test,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()

model.eval()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)

example_text = df.loc[0, 'transliteration']
inputs = tokenizer(example_text, return_tensors='pt', truncation=True, max_length=128).to(device)

gen_ids = model.generate(
    **inputs,
    max_new_tokens=64,
    num_beams=4
)

print(example_text)
print(tokenizer.decode(gen_ids[0], skip_special_tokens=True))