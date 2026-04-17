import torch
from . import model
from . import train

def train_model(input_data, ground_truth, batch_size, n_epochs, learning_rate):
    
    harModel = model.HARModel();
    trained_model, train_accuracy_list, train_loss_list = train.train_net(input_data, ground_truth, harModel, batch_size, n_epochs, learning_rate)
    print("Model trained successfully")
    return trained_model, train_accuracy_list, train_loss_list

def load_model(path):
    
    harModel = model.HARModel()
    harModel = torch.load(Path)
    return harModel

def train_cnn_model(input_data, ground_truth, batch_size, n_epochs, learning_rate):
    
    harCnnModel = model.HARModelCNN();
    trained_model, train_accuracy_list, train_loss_list = train.train_net(input_data, ground_truth, harCnnModel, batch_size, n_epochs, learning_rate)
    print("CNN Model trained successfully")
    return trained_model, train_accuracy_list, train_loss_list

def load_cnn_model(path):
    
    harCnnModel = model.HARModelCNN()
    harCnnModel = torch.load(Path)
    return harCnnModel