#model.py

import pandas as pd
from PIL import Image
import glob
import os

import numpy as np

import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torch.optim as optim

from torchvision import transforms
import torchvision.transforms as transforms
from torchvision.io import write_jpeg, write_png

import random

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 8, 5, stride=4, padding=2),            
            nn.PReLU(),
            nn.Conv2d(8, 8, 5, stride=4, padding=2),          
            nn.PReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(8, 8, 6, stride=4, padding=1),  
            nn.PReLU(),
            nn.ConvTranspose2d(8, 3, 6, stride=4, padding=1),  
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

class my_dataset(Dataset):
    def __init__(self, img_path,transform=None):
        
        image_paths = glob.glob(img_path + '/*.png')
        labels = os.path.basename(img_path)

        self.image_paths = image_paths
        self.labels = 0 
        self.transform = transform

    def __getitem__(self, index):
        path = self.image_paths[index] 
        #画像読み込み。
        img = Image.open(path)
        #transform事前処理実施
        if self.transform is not None:
            img = self.transform(img)

        label=self.labels
        image_path=self.image_paths[index]
        return img,label

    def __len__(self):
        return len(self.image_paths)

def train():
    PATH = './autoencoder.pth'
    net = Net()
    net.load_state_dict(torch.load(PATH))
    transform = transforms.Compose([transforms.Resize((128,128)), transforms.ToTensor()])

    trainset = my_dataset("./img",transform)
    trainloader = DataLoader(trainset, batch_size=1)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(net.parameters())

    for epoch in range(500):
        running_loss = 0.0
        for i, (inputs, _) in enumerate(trainloader, 0):
            y = encode_img(data=inputs,net=net)
            y = y.split(',')
            d = [int(data) for data in y]
            outputs = decode_img(d,net=net)#net(inputs)

            loss = criterion(outputs, inputs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.data
            if i % 10 == 0:
                print('[%d, %5d] loss: %.3f' %
                      (epoch + 1, i + 1, running_loss / 200))
                running_loss = 0.0
        torch.save(net, 'model_weight.pth')

    print('Finished Training')
    print('Saving Model...')
    torch.save(net.state_dict(), "autoencoder.pth")

def test():
    PATH = './autoencoder.pth'
    net = Net()
    #学習済みデータ読み込み
    net.load_state_dict(torch.load(PATH))
    transform = transforms.Compose([transforms.Resize((128,128)), transforms.ToTensor()])

    trainset = my_dataset("./cache",transform)
    trainloader = DataLoader(trainset, batch_size=4)
    for i, (images, _) in enumerate(trainloader,0):
        outputs = net(images)
        d = (outputs[0])*255
        write_png(input=d.to(torch.uint8), filename='./tmp.png')

def encode_img(data=None,net=None):
    PATH = './autoencoder.pth'
    if net == None:
        net = Net()
        net.load_state_dict(torch.load(PATH))
    #学習済みデータ読み込み
    if data==None:
        transform = transforms.Compose([transforms.Resize((128,128)), transforms.ToTensor()])
        trainset = my_dataset("./cache",transform)
        trainloader = DataLoader(trainset, batch_size=4)
        txt = []
        for i, (images, _) in enumerate(trainloader,0):
            outputs = net.encoder(images)
            d = (outputs[0])#+32)*16
            e = d
            for x in range(8):
                for y in range(8):
                    for z in range(8):
                        txt.append(int(e[x][y][z]))
            t = ','.join(map(str, txt))
    else:
        outputs = net.encoder(data)
        txt=[]
        r = random.randint(0, len(outputs)-1)
        d = (outputs[r])#+32)*16
        for x in range(8):
            for y in range(8):
                for z in range(8):
                    txt.append(int(d[x][y][z]))
        t = ','.join(map(str, txt))
    return t

def decode_img(text,net=None):
    PATH = './autoencoder.pth'
    if net == None:
        net = Net()
        net.load_state_dict(torch.load(PATH))
    #学習済みデータ読み込み
    if len(text) >= 8*8*8:
        p = []
        q = []
        r = []
        s = 0
        for x in range(8*8*8):
            a = text[x]#/16-32
            p.append(a)
            if len(p) == 8:
                q.append(p)
                p = []
            if len(q) == 8:
                r.append(q)
                q = []
        inputs = torch.tensor([r], dtype=torch.float32)
        outputs = net.decoder(inputs)
        d = (outputs[0]*256).to(torch.uint8)
        if net == None:
            write_png(input=d, filename='./tmp.png')
        return outputs

#train()
