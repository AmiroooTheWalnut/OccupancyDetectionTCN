from TCN_model import TCN
import torch
from numpy import genfromtxt
import numpy
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from pathlib import Path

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

# CHANGE FILE NAME FOR TESTING
testDataName='trainData.csv'
modelVersion = 'V1'
isRunOnCPU = True
batch_size = 256
seq_len = 21
feature_dim = 1
latent_dim = 256
model = TCN(input_dim=feature_dim, latent_dim=latent_dim, seq_len=seq_len, num_classes=3)
my_file = Path('model' + modelVersion + '.pytorch')
if my_file.is_file():
    try:
        model.load_state_dict(torch.load('model' + modelVersion + '.pytorch', weights_only=True))
    except:
        print("FAILED TO LOAD WEGHTS!")
if isRunOnCPU == False:
    model = model.cuda()
data = genfromtxt(testDataName, delimiter=',',
                              skip_header=True)
windowX,X,OccLabels = preprocessData(data)
labels = numpy.array(OccLabels, dtype=numpy.int32)
labels[labels > 2] = 2
encoded_arr = numpy.zeros((labels.size, labels.max() + 1), dtype=int)
encoded_arr[numpy.arange(labels.size), labels] = 1
labelsOneHot = encoded_arr
windowX = torch.from_numpy(windowX).to(dtype=torch.float32)
X = torch.from_numpy(numpy.array(X)).to(dtype=torch.float32)
if len(X.shape)==1:
    X=X.unsqueeze(dim=1)
if isRunOnCPU == False:
    windowX = windowX.cuda()
    X = X.cuda()
output = model(windowX, X)

predLabels = numpy.argmax(output.detach().cpu().numpy(), axis=1)
cm = confusion_matrix(labels, predLabels)
print("Test:")
if cm.shape[0]<3:
    print("Less number of classes than expected")
print(cm)
accuracy = accuracy_score(labels, predLabels)
print(accuracy)