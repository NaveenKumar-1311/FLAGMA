import torch
from torchvision import utils as vutils, datasets, transforms
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import SubsetRandomSampler
from torch import nn
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from tqdm import tqdm
import numpy as np
import pandas as pd
import random
from imutils import paths
from random import randint
import os
from PIL import Image as Image

dataset_path = '.'

if torch.cuda.is_available():  
    cuda3 = torch.device('cuda:7') 
else:  
    cuda3 = torch.device('cpu') 

train_path = dataset_path+'/Train'

NUM_CLASSES = 2
IMG_SIZE = 224

data_transforms = transformations = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

clients={}
for i in range(4):  
    train_dataset = datasets.ImageFolder('./Covid19/train/IID/Client'+str(i+1), transform=data_transforms)
    shard = torch.utils.data.Subset(train_dataset,range(len(train_dataset)))
    clients["Client_"+str(i+1)] = shard


def batch_data(data_shard, bs=2):

    trainloader = torch.utils.data.DataLoader(data_shard, batch_size=bs,
                                            shuffle=False, drop_last= True, num_workers=2)
    
    return trainloader

#process and batch the training data for each client
clients_batched = dict()
for (client_name, data) in clients.items():
    clients_batched[client_name] = batch_data(data)

test_dataset = datasets.ImageFolder('./Covid19/test', transform=data_transforms)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=2,
                                            shuffle=False, num_workers=2, drop_last=True)


# Define the ResNet model
custom_model = models.resnet50(pretrained=True)
for param in custom_model.parameters():
    param.requires_grad = False
num_features = custom_model.fc.in_features
custom_model.fc = nn.Linear(num_features, 2) # Change the last layer for 2 classes



def scale_model_weights(client_models, weight_multiplier_list):
    client_model = client_models[0].state_dict()
    for i in range(len(client_models)):
      for k in client_model.keys():
        client_models[i].state_dict()[k].float()*weight_multiplier_list[i]

    return client_models

def server_aggregate(global_model, client_models):
    global_dict = global_model.state_dict()
    for k in global_dict.keys():
        global_dict[k] = torch.stack([client_models[i].state_dict()[k].float() for i in range(len(client_models))], 0).mean(0)
    global_model.load_state_dict(global_dict)
    return global_model

def test(global_model, test_loader):
    global_model.eval()
    loss = nn.CrossEntropyLoss()
    test_loss = 0
    correct = 0
    test_size = len(test_loader.dataset)
    predictions = []
    with torch.no_grad():
        TP = 0
        FP = 0
        TN = 0
        FN = 0
        for data, target in test_loader:
            data, target = data.to(cuda3), target.to(cuda3)
            output = global_model(data)
            test_loss += loss(output, target) # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            predictions.append(pred.tolist())
            correct += pred.eq(target.view_as(pred)).sum().item()

            # calculate TP, FP, TN, FN
            TP += ((pred == 1) & (target == 1)).sum().item()
            FP += ((pred == 1) & (target == 0)).sum().item()
            TN += ((pred == 0) & (target == 0)).sum().item()
            FN += ((pred == 0) & (target == 1)).sum().item()

            del data
            del target
        test_loss /= test_size
        acc = correct / test_size
        sensitivity = TP / (TP + FN)
        specificity = TN / (TN + FP)


    return acc, test_loss, sensitivity, specificity



global_model = custom_model.to(cuda3)

learning_rate = 0.001 
global_epochs = 150
local_epochs = 10

model_path = "./surrogate_IID_0.pt"
surrogate_model = custom_model.to(cuda3)
state_dict = torch.load(model_path, map_location=torch.device('cpu'))

# print(CustomCNN)

# for name, para in global_model.named_parameters():
#     print(name, len(torch.flatten(para).cpu().detach().numpy()), para.shape)


surrogate_model.load_state_dict(state_dict)
surrogate_model.eval()

optimizer  = torch.optim.SGD(global_model.parameters(), lr=learning_rate)
criterion  = nn.CrossEntropyLoss()
        
GTA = []
for g_epoch in range(global_epochs):

    client_names= list(clients_batched.keys())
    random.shuffle(client_names)
    
    client_names_sel = client_names
    print(client_names_sel)
    
    client_models = []
    scaling_factor = []
    clients_data_list = []

    #loop through each client and create new local model
    for client in tqdm(client_names_sel):
        local_model = custom_model.to(cuda3)
        local_model.load_state_dict(global_model.state_dict())
        optimizer  = torch.optim.SGD(local_model.parameters(), lr=learning_rate)
        loss_func  = nn.CrossEntropyLoss()
        local_model.train()
        for epoch in range(local_epochs):
          client_data_size = 0
          for batch_idx, (data, target) in enumerate(clients_batched[client]):
            if client == "clients_1": 
                    for j in range (0, 2):
                        org_probs = surrogate_model(data[j].clone().to(cuda3).unsqueeze(0))
                        confused_class = torch.topk(org_probs.squeeze(), 2, dim=0, largest=True, sorted=True).indices[1]
                        target[j]=confused_class
            client_data_size += len(target)
            data, target = data.to(cuda3), target.to(cuda3)
            optimizer.zero_grad()
            output = local_model(data)
            loss = criterion(output, target.long())
            loss.backward()
            optimizer.step()
            del data
            del target
        
        client_models.append(local_model)
        clients_data_list.append(client_data_size)
        del local_model

    tot_data = sum(clients_data_list)
    scaling_factor = [client_data / tot_data for client_data in clients_data_list]
    client_models = scale_model_weights(client_models, scaling_factor)
    global_model = server_aggregate(global_model,client_models)
    
    global_acc, global_loss, sensitivity, specificity = test(global_model, test_loader)
    print('global_epochs: {} | global_loss: {} | IID global_accuracy: {} | sensitivity: {} | specificity: {}'.format(g_epoch+1, global_loss, global_acc, sensitivity, specificity))
    GTA.append(global_acc)
    # np.save('./basewithoutattack/predictions_base20withoutattack772022_heter_'+str(g_epoch)+'.npy', predictions)
    np.save('./FL1A-resnet50-covid19-IID-dlf.npy', GTA)
    np.save('./FL1A-sensitivity-resnet50-covid19-IID-dlf.npy', sensitivity)
    np.save('./FL1A-specificity-resnet50-covid19-IID-dlf.npy', specificity)
    

    # torch.save(global_model.state_dict(),'./surrogate_IID_0.pt')


print('Federated learning process completed...ok')
print('--------------------------------')


