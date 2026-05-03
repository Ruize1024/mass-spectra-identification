"""
This lightweight residual neural network is derived from the following article:
    Rapid Prediction of Electron–Ionization Mass Spectrometry Using Neural Networks
    ACS Cent. Sci. 2019, 5, 4, 700–708    https://doi.org/10.1021/acscentsci.9b00085
"""

import os
import signal

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, num_hidden_units, num_inter_units=1000):
        super(ResidualBlock, self).__init__()

        self.batch_norm1 = nn.BatchNorm1d(num_hidden_units)
        self.batch_norm2 = nn.BatchNorm1d(num_inter_units)
        self.dense1 = nn.Linear(num_hidden_units, num_inter_units)
        self.dense2 = nn.Linear(num_inter_units, num_hidden_units)

        nn.init.kaiming_normal_(self.dense1.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.dense2.weight, nonlinearity='relu')

    def forward(self, x):
        identity = x

        x = self.batch_norm1(x)
        x = self.dense1(x)
        x = F.relu(x, inplace=False)

        x = self.batch_norm2(x)
        x = self.dense2(x)
        x = F.relu(x, inplace=False)

        x = x + identity
        x = F.relu(x, inplace=False)

        return x


class ResidualNN(nn.Module):
    def __init__(self, input_size=2000, hidden1_size=1000, hidden2_size=500, output_size=200, state=r'performance'):
        super(ResidualNN, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden1_size)
        self.fc2 = nn.Linear(hidden1_size, hidden2_size)
        self.fc3 = nn.Linear(hidden2_size, output_size)
        self.sigmoid = nn.Sigmoid()

        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.fc2.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.fc3.weight, nonlinearity='relu')

        self.residual_block1 = ResidualBlock(hidden2_size)
        self.residual_block2 = ResidualBlock(hidden2_size)

        self.state = state

    def forward(self, x):
        assert not torch.isnan(x).any(), r'Inputs contain NaN.'
        assert not torch.isinf(x).any(), r'Inputs contain Inf.'

        x = F.relu(self.fc1(x), inplace=False)
        x = F.relu(self.fc2(x), inplace=False)

        x = self.residual_block1(x)
        x = self.residual_block2(x)

        x = self.fc3(x)
        if self.state == r'classification':
            x = self.sigmoid(x)
        elif self.state == r'performance':
            pass
        else:
            print(rf'Invalid model state {self.state}!')
            pid = os.getpid()
            os.kill(pid, signal.SIGTERM)

        return x
