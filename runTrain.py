from TCN_model import TCN
import torch
import torch.nn as nn
from numpy import genfromtxt
import numpy
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from torch.optim import lr_scheduler
from pathlib import Path
import torch.optim as optim

def preprocessData(inputCO2):
    """Assuming that occupancy is in column 0 and CO2 is in column 1"""
    counter = 0
    windowX = numpy.zeros((inputCO2.shape[0] - seq_len, feature_dim, seq_len))
    X = []
    Occ = []
    for i in range((int)((seq_len - 1) / 2), inputCO2.shape[0] - ((int)((seq_len - 1) / 2)) - 1):
        for j in range(-((int)((seq_len - 1) / 2)), (int)((seq_len - 1) / 2)):
            windowX[counter, 0, j + (int)((seq_len - 1) / 2)] = inputCO2[i + j,1]
        X.append(windowX[counter, 0, (int)((seq_len - 1) / 2)])
        Occ.append(inputCO2[i,0])
        counter = counter + 1
    return windowX,X,Occ

# CHANGE THE FILE NAME FOR TRAINING
trainDataName='trainData.csv'
modelVersion = 'V1'
continueTrain = True
isRunOnCPU = True
batch_size = 256
seq_len = 21
feature_dim = 1
latent_dim = 256
numTrainIterates=5000
model = TCN(input_dim=feature_dim, latent_dim=latent_dim, seq_len=seq_len, num_classes=3)
my_file = Path('model' + modelVersion + '.pytorch')
if my_file.is_file() and continueTrain == True:
    try:
        model.load_state_dict(torch.load('model' + modelVersion + '.pytorch', weights_only=True))
    except:
        print("FAILED TO LOAD WEGHTS!")
if isRunOnCPU == False:
    model = model.cuda()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)
data = genfromtxt(trainDataName, delimiter=',',
                              skip_header=True)
windowX,X,Occ = preprocessData(data)
labels = numpy.array(Occ, dtype=numpy.int32)
labels[labels > 2] = 2
encoded_arr = numpy.zeros((labels.size, labels.max() + 1), dtype=int)
encoded_arr[numpy.arange(labels.size), labels] = 1
labelsOneHot = encoded_arr
indices = numpy.arange(windowX.shape[0])
counter = 1
scheduler = lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.995)
for epoch in range(numTrainIterates):
    chosen_indices = torch.from_numpy(numpy.random.choice(indices, size=batch_size, replace=False))
    batchSampledX = torch.from_numpy(windowX[chosen_indices, :, :]).to(dtype=torch.float32)
    batchSampledDirX = torch.from_numpy(numpy.array(X)[chosen_indices]).to(dtype=torch.float32)
    if len(batchSampledDirX.shape)==1:
        batchSampledDirX=batchSampledDirX.unsqueeze(dim=1)
    batchSampledLabels = torch.from_numpy(labelsOneHot[chosen_indices, :]).to(dtype=torch.float32)

    optimizer.zero_grad()
    if isRunOnCPU == False:
        batchSampledX = batchSampledX.cuda()
        batchSampledLabels = batchSampledLabels.cuda()
        batchSampledDirX = batchSampledDirX.cuda()
    output = model(batchSampledX, batchSampledDirX)
    loss = criterion(output, batchSampledLabels)
    loss.backward()
    optimizer.step()
    scheduler.step()
    if counter > 99:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}, lr: {scheduler.get_lr()}")
        counter = 0
    counter = counter + 1

predLabels = numpy.argmax(output.detach().cpu().numpy(), axis=1)
labels = numpy.argmax(batchSampledLabels.detach().cpu().numpy(), axis=1)
cm = confusion_matrix(labels, predLabels)
print("Train:")
if cm.shape[0]<3:
    print("Less number of classes than expected")
print(cm)
accuracy = accuracy_score(labels, predLabels)
print(accuracy)

torch.save(model.state_dict(), 'model' + modelVersion + '.pytorch')