import discord
import tempfile

import urllib.request
from PIL import Image

import numpy as np

import torch
from torchvision import datasets, models, transforms
from torchvision.io import read_image
from torchvision.models import resnet50, ResNet50_Weights

from transformers import DataCollatorForLanguageModeling
from transformers import TrainingArguments
from transformers import Trainer
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(device)

import time
import datetime
from skimage.io import imsave

from sys import byteorder
import img as img_gen

# GPT部門
model = AutoModelForCausalLM.from_pretrained("rinna/japanese-gpt2-medium")
tokenizer = AutoTokenizer.from_pretrained("rinna/japanese-gpt2-medium")
#model = AutoModelForCausalLM.from_pretrained("output")
#tokenizer = AutoTokenizer.from_pretrained("output")
model.to(device)
tokenizer.do_lower_case = True

# 画像生成部門
def image_fake(text):
    # 不要物を消す
    text = text.replace('<image>','').replace('</i>','')
    # もはや暗号と化した画像データをエンコードした数字文をリスト化して処理しやすくする。
    # 当時は知らなかったが、VAEじゃなくて、VQ-GANを使うべきだろう。
    datas = text.split(',')
    # このままだと文字形式だからfloat形式に直す
    # "nums_a = [int(x) for x in strs]" のように書くとよさげ
    datas = [int(data) for data in datas]
    img_gen.decode_img(datas)

def generate_reply(inp, num_gen=1):
    global all_text
    inp = all_text+"</s><s>"+inp+"[SEP]"
    input_text = str(inp)
    input_ids = tokenizer.encode(input_text, return_tensors='pt').to(device)
    out = model.generate(input_ids, do_sample=True, max_length=1500, num_return_sequences=num_gen, top_p=0.95, top_k=50, bad_words_ids=[[1],[5]], no_repeat_ngram_size=6)
    p = 0
    sen = ""
    for sent in tokenizer.batch_decode(out):
        sent = sent.split('[SEP]')[-1]
        sent = sent.replace('</s>', '')
        sent = sent.replace('<br>', '\n')
        sent = sent.replace('<unk>', '')
        if p < len(sent):
            sen = sent
        p = len(sent)
    return sen

def load_dataset(tokenizer,txt):
    # 訓練データの準備
    train_texts = txt.split('</s>')
    train_encodings = tokenizer(train_texts,
                                truncation=True,
                                padding=True)
    return Dataset.from_dict(train_encodings)

def learn(tokenizer, model, txt):
    train_dataset = load_dataset(tokenizer,txt)

    # Data collator
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer,mlm=False)

    # 学習パラメータ
    # 当時は知らなかったが、LoRAを使ったり、蓄積的な学習の手段を取るべきだろう。
    training_args = TrainingArguments(
    output_dir="./out",
    overwrite_output_dir=True,
    num_train_epochs=2,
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
    model.save_pretrained("rinna/japanese-gpt2-medium")
    tokenizer.save_pretrained("rinna/japanese-gpt2-medium")
    return model, tokenizer

# 添付ファイルをダウンロードする
def save_tempu(url, save_pass):
    print(url)
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-agent", "Mozilla/5.0")]
    urllib.request.install_opener(opener)
    urllib.request.urlretrieve(url, save_pass)
    return

all_text = ""
send = ""
save_pass= ""
TOKEN = 'Discord Token here'

intents = discord.Intents.default()
intents.message_content = True
client = discord.Client(intents=intents)

sleep_flag = False
# 睡眠機能
def sleeper():
    global model, tokenizer, save_pass, device, all_text, sleep_flag
    pext = ""
    with open('learn.txt','r', encoding="UTF-8") as f:
        pext += f.read()
    with open('gpt2_train_data.txt','r', encoding='UTF-8') as f:
        pext += f.read()
    time.sleep(1)
    img_gen.train()
    model, tokenizer = learn(tokenizer,model,pext)

@client.event
async def on_ready():
    print('ログインしました')

def make_reply(text):
    global all_text
    if len(all_text) > 750:
        all_text = all_text[len(all_text)//2:]
    bot = generate_reply(text)
    send = bot
    if bot == "" or bot == " ": bot = None
    if bot != None:
        if bot in "<image>":
            # Image generation
            pos = bot.find("<image>")
            start_pos += 7
            end_pos = bot.find("</i>")
            if end_pos == -1: end = len(bot)
            for x in range(start_pos, end_pos):
                txt += bot[x]
            image_fake(txt)
        else:
            # Text
            return bot
    return "???"

@client.event
async def on_message(message):
    global send, model, tokenizer, save_pass, device, all_text
    # 自問自答は回避
    if message.author.bot:
        return
    text = message.content[1:]
    # 画像が送られている可能性があるから処理する
    if len(message.attachments) > 0:
        total_images = len(message.attachments)
        for index, attachment in enumerate(message.attachments, start=1):
            #画像だあああ!ダウンロードして保存するぞ!
            img_data = await attachment.read()
            with tempfile.NamedTemporaryFile(delete=False) as temp_file:
                temp_file.write(img_data)
            # 保存完了。画像からチャットしないと
            img = Image.open(temp_file.name)
            # 画像認識
            img_resized = img.resize((128, 128))
            img_resized.save('cache/output.png', quality=90)
            text = img_gen.encode_img()
            # オブジェクト状態把握
            text = "<image>" + text + "</i>"
            print(text)
            print(len(text))
            img_resized = img.resize((128, 128))
            dt_now = datetime.datetime.now()
            image_fake(text)
            # 保存
            img_resized.save("./img/"+dt_now.strftime('%Y_%m_%d_%H_%M_%S')+'.png', quality=90)
    else:
        if message.content[0] != "!" and message.content[0] != "！":
            return
    # テキスト内容を保存
    if send!="" and text!="":
        pext = "<s>"+send+"[SEP]"+text+"</s>"
        all_text += pext
        with open('learn.txt','a', encoding="UTF-8") as f:
            f.write(pext)
    # 返信処理しなくては
    bot = make_reply(text)
    await message.channel.send(bot)
    send = bot

client.run(TOKEN)
