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
from grad_cam import generate_perturbed_images


torch.manual_seed(42)
np.random.seed(42)

dataset_path = '.'

if torch.cuda.is_available():  
    cuda3 = torch.device('cuda:4') 
else:  
    cuda3 = torch.device('cpu') 

train_path = dataset_path+'/Train'

NUM_CLASSES = 7
IMG_SIZE = 224

data_transforms = transformations = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])



train_dataset = datasets.ImageFolder('./Train', transform=data_transforms)
num_train = len(train_dataset)
print('number of training samples :', num_train)


# In[8]:


train_sampler, test_sampler = torch.utils.data.random_split(train_dataset, (round(1*len(train_dataset)), round(0*len(train_dataset))))


# test_dataset = GTSRB(root_dir='.', csv_file=test_csv_file_path, transform= data_transforms)
print('number of training samples :', len(train_sampler))



def create_clients(data, num_clients, initial, alpha):
    client_names = ['{}_{}'.format(initial, i+1) for i in range(num_clients)]
    training_data_size = len(data)

    # create a dirichlet distribution with concentration parameter alpha
    proportions = np.random.dirichlet(np.ones(num_clients)*alpha)

    # calculate the number of data samples for each client
    shard_sizes = (proportions * training_data_size).astype(int)
   
    shards = []
    start_idx = 0
    # assign data shards to each client
    for i in range(num_clients):
        shard = torch.utils.data.Subset(data, range(start_idx, start_idx + shard_sizes[i]))
        shards.append(shard)
        start_idx += shard_sizes[i]
        
    for i in range(len(shards)):
        print('client {}: data size: {}'.format(client_names[i], len(shards[i])))
        
    return {client_names[i]: shards[i] for i in range(len(client_names))}

clients = create_clients(train_sampler, num_clients=16,initial='clients', alpha=10)
print('Clients created..done')



def batch_data(data_shard, bs=32):

    trainloader = torch.utils.data.DataLoader(data_shard, batch_size=bs,
                                            shuffle=False, drop_last= True, num_workers=2)
    
    return trainloader


# In[15]:


#process and batch the training data for each client
clients_batched = dict()
for (client_name, data) in clients.items():
    clients_batched[client_name] = batch_data(data)


test_dataset = datasets.ImageFolder('./Test', transform=data_transforms)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=2,
                                            shuffle=False, num_workers=2, drop_last=True)

print('number of testing samples :', len(test_dataset))



#Define the ResNet model
custom_model = models.resnet18(pretrained=True)
for param in custom_model.parameters():
    param.requires_grad = False
num_features = custom_model.fc.in_features
custom_model.fc = nn.Linear(num_features, 7) # Change the last layer for 7 classes


# # Load VGG16 model
# custom_model = models.vgg16(pretrained=True)

# # Freeze all the model parameters
# for param in custom_model.parameters():
#     param.requires_grad = False

# # Get the number of input features for the last layer
# num_features = custom_model.classifier[-1].in_features

# # Replace the last layer with a new fully connected layer with 2 output classes
# custom_model.classifier[-1] = nn.Linear(num_features, 2)

def MSimBA(model, x, y, num_iters, epsilon):
    
    x_org = x.clone()
    n_dims = x.reshape(1, -1).size(1)
    perm = torch.randperm(n_dims)
    org_probs = model(x)
    confused_class = torch.topk(org_probs.squeeze(), 2, dim=0, largest=True, sorted=True).indices[1]
    confused_prob = org_prob[0, confused_class]
    last_prob = get_probs(model, x_org, confused_class)
    new_class = y.clone()
    i = 0
    k = 1

    while ((i < num_iters) and ((y == new_class) or (torch.abs((output)[:, y] - (output)[:, new_class]) <= 0.1))):
        
        diff = torch.zeros(n_dims).to(cuda3)
        diff[perm[i % len(perm)]] = epsilon
        perturbation = diff.reshape(x.size())

        left_prob = get_probs(model, (x - perturbation), confused_class)
        
        if left_prob > last_prob:
            x = (x - perturbation)
            last_prob = left_prob
    
        else:
            right_prob = get_probs(model, (x + perturbation).to(cuda3), confused_class)
            if right_prob > last_prob:
                x = (x + perturbation)
                last_prob = right_prob

        output = model(x)
        new_class = torch.argmax(output)

        i += 1
    
    del diff
    torch.cuda.empty_cache()
        
    del model
    torch.cuda.empty_cache()

    return x, output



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
    """This function test the global model on test data and returns test loss and test accuracy """
    global_model.eval()
    loss = nn.CrossEntropyLoss()
    test_loss = 0
    correct = 0
    test_size = len(test_loader.dataset)
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(cuda3), target.to(cuda3)
            output = global_model(data)
            test_loss += loss(output, target) # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()
            del data
            del target

    test_loss /= test_size
    acc = correct / test_size

    return acc, test_loss


global_model = custom_model.to(cuda3)

learning_rate = 0.001 
global_epochs = 100
local_epochs = 1

optimizer  = torch.optim.SGD(global_model.parameters(), lr=learning_rate)
criterion  = nn.CrossEntropyLoss()
        
GTA = []

threshold = 5
epsilon = 10
for g_epoch in range(global_epochs):

    client_names= list(clients_batched.keys())
    # random.shuffle(client_names)
    
    client_names_sel = client_names
    # print(client_names_sel)
    
    client_models = []
    scaling_factor = []
    clients_data_list = []

    

    #loop through each client and create new local model

    for client in tqdm(client_names):
        if client not in  ["clients_1", "clients_3", "clients_5", "clients_7", "clients_9"] :
            # print("Executing...", client)

            local_model = custom_model.to(cuda3)
            local_model.load_state_dict(global_model.state_dict())
            optimizer  = torch.optim.SGD(local_model.parameters(), lr=learning_rate)
            local_model.train()
            for epoch in range(local_epochs):
                client_data_size = 0

                for batch_idx, (data, target) in enumerate(clients_batched[client]):
                    client_data_size += len(target)
                    data, target = data.to(cuda3), target.to(cuda3)
                    optimizer.zero_grad()
                    output = local_model(data)
                    loss = criterion(output, target.long())
                    loss.backward()
                    optimizer.step()
                    del data
                    torch.cuda.empty_cache()

                    del target
                    torch.cuda.empty_cache()


        else:
            
            local_model = custom_model.to(cuda3)
            local_model.load_state_dict(global_model.state_dict())
            optimizer  = torch.optim.SGD(local_model.parameters(), lr=learning_rate)
            local_model.train()
           
            for epoch in range(local_epochs):
                client_data_size = 0

                for batch_idx, (data, target) in enumerate(clients_batched[client]):
                    # print(batch_idx)


                    client_data_size += len(target)
                    data, target = data.to(cuda3), target.to(cuda3)

                    org_img = data.clone()
                    org_label = target.clone()
                    # images_batch = torch.zeros(2, 3, 224, 224)
                    # labels_batch = torch.zeros(num)
                    # Generate "num" adversarial samples per batch
                    # print(target)
                    for j in range (0, 32):
                        target[j] = torch.tensor(7) - 1 - target[j]
                    # print(target)

                    
                    optimizer.zero_grad()
                    output = local_model(data)
                    loss = criterion(output, target.long())
                    loss.backward()
                    optimizer.step()
                    del data
                    # torch.cuda.empty_cache()

                    del target
                    # torch.cuda.empty_cache()

            # bad_weights=[]
            # for name, para in local_model.named_parameters():
            #     bad_weights.append(para.view(-1))
            # bad_weights = torch.cat(bad_weights)
          
            
            # gd_weights=[]

            # for name, para in global_model.named_parameters():
            #     gd_weights.append(para.view(-1))
            # gd_weights = torch.cat(gd_weights)
            # dist = torch.dist(bad_weights, gd_weights)

            # dist = torch.dist(bad_weights, gd_weights)
            # print(dist)
            

            # global_acc1, global_loss, sens, spec = test(local_model, test_loader)
            # print(global_acc1)

            # global_acc2, global_loss, sens, spec = test(global_model, test_loader)
            # print(global_acc2)

            # print("I am here", abs(global_acc2 - global_acc1))
            # visibility.append(abs(global_acc2 - global_acc1))
            # np.save('./flagma1A-IID-5A-resnet18-dist-slf.npy', visibility)
            # print(dist)
            # dist = F.cosine_similarity(bad_weights, gd_weights)
            # print(dist)
            # Adjust epsilon based on the euclidean distance
            # if abs(global_acc2 - global_acc1) < 0.5:
            #     epsilon =  epsilon + 0.5
            # else:
            #     epsilon =  epsilon - 0.5
            # print("epsilon: ", epsilon)

        client_models.append(local_model)
        clients_data_list.append(client_data_size)
        del local_model
        # torch.cuda.empty_cache()

    tot_data = sum(clients_data_list)
    scaling_factor = [client_data / tot_data for client_data in clients_data_list]
    client_models = scale_model_weights(client_models, scaling_factor)
    global_model = server_aggregate(global_model,client_models)
    
    global_acc, global_loss = test(global_model, test_loader)
    print('global_epochs: {} | global_loss: {} | global_accuracy: {}'.format(g_epoch+1, global_loss, global_acc))
    GTA.append(global_acc)
    # sensitivity.append(sens)
    # specificity.append(spec)

    # print(global_acc,'|',sens,'|',spec)

    # np.save('./basewithoutattack/predictions_base20withoutattack772022_heter_'+str(g_epoch)+'.npy', predictions)
    np.save('./flagma5A-ham10000-resnet18-gta-slf.npy', GTA)
    # np.save('./flagma1A-IID-vgg16-sensitivity.npy', sensitivity)
    # np.save('./flagma1A-IID-vgg16-specificity.npy', specificity)


    # torch.save(global_model.state_dict(),'./surrogate_IID_0.pt')


print('Federated learning process completed...ok')
print('--------------------------------')


