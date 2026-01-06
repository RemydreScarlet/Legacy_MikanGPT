import torch
from transformers import DataCollatorForLanguageModeling
from transformers import TrainingArguments
from transformers import Trainer
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained("rinna/japanese-gpt2-small")
tokenizer.do_lower_case = True
model = AutoModelForCausalLM.from_pretrained("./output")
model.to(device)
model.eval()

def generate_reply(inp, num_gen=1):
    input_text = "<s>" + str(inp) + "[SEP]"
    input_ids = tokenizer.encode(input_text, return_tensors='pt').to(device)
    out = model.generate(input_ids, do_sample=True, max_length=128, num_return_sequences=num_gen, top_p=0.95, top_k=50, bad_words_ids=[[1], [5]], no_repeat_ngram_size=3)

    for sent in tokenizer.batch_decode(out):
        send = sent
        sent = sent.split('[SEP]</s>')[1]
        sent = sent.replace('</s>', '')
        sent = sent.replace('<br>', '\n')
        sent = sent.replace('<unk>', '')
        print(sent)
    return sent

def load_dataset(tokenizer,txt):
    # 訓練データの準備
    train_texts = [txt]
    train_encodings = tokenizer(train_texts,
                                truncation=True,
                                padding=True)
    return Dataset.from_dict(train_encodings)

def learn(tokenizer, model, txt):
    train_dataset = load_dataset(tokenizer,txt)

    # Data collator
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer,mlm=False)

    # 学習パラメータ（下記設定は、一例です。）
    # 学習パラメータ（下記設定は、一例です。）
    training_args = TrainingArguments(
    output_dir="./out",
    overwrite_output_dir=True,
    num_train_epochs=1,
    per_device_train_batch_size=1,
    save_steps=10_000,
    save_total_limit=2,
    )
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
    )
    # Training
    trainer.train()

    # 学習済モデルを保存する
    model.save_pretrained("./gpt2-japanese")
    tokenizer.save_pretrained("./gpt2-japanese")
    return model

i = ""
send = ""
while True:
    if send!="" and i!="": model = learn(tokenizer,model,"<s>"+send+"[SEP]"+i+"</s>")
    i = input(">")
    send = generate_reply(i)
