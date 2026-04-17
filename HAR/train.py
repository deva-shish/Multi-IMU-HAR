import torch
from torch import nn
import time
import torch.optim as optim
from torch.autograd import Variable
import os
from . import dataset

def train_net(input_data, ground_truth, model, batch_size, n_epochs, learning_rate):

    net = model
    net.train()
    
    # Loss
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    
    #initialize variables
    train_correct = 0
    train_acc = 0
    running_loss = 0

    train_accuracy_list = []
    train_loss_list = []

    data_loader = dataset.dataset(input_data, ground_truth)

    params = {'batch_size': batch_size,
          'shuffle': True}
    
    train_data = torch.utils.data.DataLoader(data_loader, **params)
    print("Length of data loader:", len(data_loader))
    
    training_start_time = time.time()
    for epoch in range(n_epochs):

        for i, data in enumerate(train_data):
            # unpack data in dataloader to the inputs and labels
            inputs, labels = data

            inputs = inputs
            labels = labels
        
            # variable
            inputs, labels = Variable(inputs), Variable(labels)
       
            y_pred = net(inputs.float())
        
            # Loss
            loss = criterion(y_pred, labels)
            # print(epoch, i, loss.data[0])
        
            # Zero the gradients, backward pass, update weights
            opt.zero_grad()
            loss.backward()
            opt.step()

            # Compute Loss and Accuracy      
            running_loss += loss.item()
            
            #get the actual prediction
            scores, prediction = torch.max(y_pred.data, 1)
            
            
            #add the amount got right in the batch to the total got right for the epoch
            train_correct += int(sum(prediction == labels))
            
            
        train_acc = train_correct/len(ground_truth)
        train_loss = running_loss/len(train_data)
        print(f'Epoch: {epoch+1}\n training loss: {train_loss:.5f}, training acc: {train_acc}')
        train_accuracy_list.append(train_acc)
        train_loss_list.append(train_loss)
        train_correct = 0
        train_acc = 0
        running_loss = 0

    print("Training finished, took {:.4f}s".format(time.time() - training_start_time))
    return net, train_accuracy_list, train_loss_list