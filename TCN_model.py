import torch.nn as nn
import torch

class TCN(nn.Module):
    def __init__(self, input_dim, latent_dim, seq_len, num_classes):
        super(TCN, self).__init__()
        self.seq_len = seq_len
        self.latent_dim = latent_dim

        self.convSkip = nn.Conv1d(input_dim, 64, 1)

        self.conv1d1 = nn.Conv1d(input_dim, 64, 5, dilation=1, padding=2)
        self.conv1d2 = nn.Conv1d(64, 64, 5, dilation=2, padding=4)
        self.conv1d3 = nn.Conv1d(64, 64, 5, dilation=4, padding=8)
        self.conv1d4 = nn.Conv1d(64, 64, 5, dilation=8, padding=16)
        self.layerNorm1 = nn.LayerNorm(normalized_shape=[64, seq_len])
        self.layerNorm2 = nn.LayerNorm(normalized_shape=[64, seq_len])
        self.layerNorm3 = nn.LayerNorm(normalized_shape=[64, seq_len])
        self.layerNorm4 = nn.LayerNorm(normalized_shape=[64, seq_len])
        self.drop = nn.Dropout(p=0.01)
        self.activation = nn.ReLU()

        self.lastMaxPool = nn.MaxPool1d(5)
        self.flatten = nn.Flatten(start_dim=1, end_dim=2)

        self.directInput = nn.Linear(1, 64)
        self.activationInput = nn.Tanh()

        self.output_layer = nn.Linear(latent_dim + 64, num_classes)
        self.activationLast = nn.LeakyReLU()
        self.finalClassProb = nn.Softmax()

    def forward(self, x, xDir):
        convO = self.conv1d1(x)
        norm = self.layerNorm1(convO)
        drop = self.drop(norm)
        act = self.activation(drop)

        skippedConv = self.convSkip(x)
        addedPart1 = skippedConv + act

        convO = self.conv1d2(addedPart1)
        norm = self.layerNorm2(convO)
        drop = self.drop(norm)
        act = self.activation(drop)

        addedPart2 = addedPart1 + act

        convO = self.conv1d3(addedPart2)
        norm = self.layerNorm3(convO)
        drop = self.drop(norm)
        act = self.activation(drop)

        addedPart3 = addedPart2 + act

        convO = self.conv1d3(addedPart3)
        norm = self.layerNorm4(convO)
        drop = self.drop(norm)
        act = self.activation(drop)

        tcnBranch = self.lastMaxPool(act)
        flattenedTCNBranch = self.flatten(tcnBranch)

        dirX = self.directInput(xDir)
        dirXActivated = self.activationInput(dirX)
        mixedVals = torch.cat((flattenedTCNBranch, dirXActivated), dim=1)
        out = self.output_layer(mixedVals)  # (batch, seq_len, input_dim)
        outActivated = self.activationLast(out)
        outClassified = self.finalClassProb(outActivated)
        return outClassified