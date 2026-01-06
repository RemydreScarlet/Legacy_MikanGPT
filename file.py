import csv

raw_data = []
pre_data = []
new_data = []

# 全体をコピー
print("Copy")
with open('data/data3.csv', encoding='utf-8') as f:
    reader = csv.reader(f)
    for row in reader:
        raw_data.append(row)

# 0行とAuthorID Date Attachments Reactionsはいらない。
# AuthorIDは0列 Dateは2列 4列,5列もいらない。
# 必要なのは、1列、3列目のみ。
for i in range(1,len(raw_data)):
    tmp = [raw_data[i][1],raw_data[i][3]]
    pre_data.append(tmp)

# 同じ発言で並んでいるものを接合する。
# pre_dataの時点で、0列目に名前が来ているので、前の名前と一致していればリストに加える。
speaker = ""
talk = ""
for i in range(len(pre_data)):
    if pre_data[i][1] != "":
        if speaker == pre_data[i][0]:
            # 同じ発言で並んでる!
            talk += " "+pre_data[i][1]
        else:
            new_data.append([speaker,talk])
            # 並んでなかったわ
            talk = pre_data[i][1]
            speaker = pre_data[i][0]

me = 'normaimposter'
me_data = ""
you_data = ""
text = ""

for i in range(len(new_data)):
    if new_data[i][0] == me:
        me_data = new_data[i][1]
    else:
        you_data = new_data[i][1]
    if you_data != "" and me_data != "":
        text += "<s>"+me_data+"[SEP]"+you_data+"</s>"
        me_data = ""
        you_data = ""

with open("gpt2_train_data.txt", 'w', encoding='utf-8') as output_file:
    output_file.write(text + '\n')
