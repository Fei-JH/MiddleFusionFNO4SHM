# -*- coding: utf-8 -*-
"""
Created on Fri Jun 21 17:31:07 2024 (JST)

@author: Jinghao FEI
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1):
        super(SpectralConv1d, self).__init__()

        """
        1D Fourier layer. It does FFT, linear transform, and Inverse FFT.
        """

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  #Number of Fourier modes to multiply, at most floor(N/2) + 1

        self.scale = (1 / (in_channels*out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, dtype=torch.cfloat))

    # Complex multiplication
    def compl_mul1d(self, input, weights):
        # (batch, in_channel, x ), (in_channel, out_channel, x) -> (batch, out_channel, x)
        return torch.einsum("bix,iox->box", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        #Compute Fourier coeffcients up to factor of e^(- something constant)
        x_ft = torch.fft.rfft(x)

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-1)//2 + 1,  device=x.device, dtype=torch.cfloat)
        out_ft[:, :, :self.modes1] = self.compl_mul1d(x_ft[:, :, :self.modes1], self.weights1)

        #Return to physical space
        x = torch.fft.irfft(out_ft, n=x.size(-1))
        return x


class FNO1d(nn.Module):
    def __init__(self, modes, width, grid_n, proj_w, F_layers):
        super(FNO1d, self).__init__()
        self.modes1 = modes
        self.width = width
        self.proj_w = proj_w
        self.grid_n = grid_n
        self.padding = 2  # pad the domain if input is non-periodic
        self.F_layers = F_layers  # number of Fourier layers

        self.fc0 = nn.Linear(grid_n, self.width)  # input channel is 2: (a(x), x)

        # Create lists to hold the spectral conv and weight layers
        self.convs = nn.ModuleList([SpectralConv1d(self.width, self.width, self.modes1) for _ in range(self.F_layers)])
        self.ws = nn.ModuleList([nn.Conv1d(self.width, self.width, 1) for _ in range(self.F_layers)])
        
        self.fc1 = nn.Linear(self.width, proj_w)
        self.fc2 = nn.Linear(proj_w, 1)

    def forward(self, x):
        x = self.fc0(x)
        x = x.permute(0, 2, 1)  # Change the order to (batchsize, channels, sequence)

        for conv, w in zip(self.convs, self.ws):
            x1 = conv(x)
            x2 = w(x)
            x = x1 + x2
            x = F.gelu(x)  # Apply GELU after each layer's sum

        x = x.permute(0, 2, 1)  # Change the order back to (batchsize, sequence, channels)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x

    