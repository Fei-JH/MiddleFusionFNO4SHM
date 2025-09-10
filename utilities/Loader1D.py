# -*- coding: utf-8 -*-
"""
Created on Fri Jun 21 16:00:22 2024 (JST)

@author: Jinghao FEI
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from . import utilkit as kit

class Loader1D:
    def __init__(self, in_chan, out_chan, data_path, ntrain, nvalid, itplen=None, batch_size=None):
        # Load initial data
        self.x_data, self.y_data, self.freq_data = kit.load_training_data(in_chan, out_chan, data_path, freq=True)
        self.freq_data = self.freq_data.unsqueeze(1)

        # Validate dimensions
        self.x_len = self.x_data['x1_data'].shape[1]
        self.y_len = self.y_data['y1_data'].shape[1]

        # Create grid for interpolation
        grid_idx = np.linspace(0, 1, num=itplen, endpoint=True)
        self.grid = torch.from_numpy(grid_idx).to(dtype=torch.float).reshape(1, -1, 1)

        # Interpolate data if interpolation length is specified
        if itplen:
            self.x_data, self.y_data = kit.interpolate(self.x_data, self.y_data, itplen, interpolator=kit.linear)

        # Save parameters
        self.ntrain = ntrain
        self.nvalid = nvalid
        self.batch_size = batch_size

    def gen_tensor(self, reerror=True, grid=True):
        # Split data into training and validation sets
        x_train, x_valid, y_train, y_valid = {}, {}, {}, {}
        for key, data in self.x_data.items():
            if self.ntrain + self.nvalid > data.shape[0] and reerror:
                raise OverflowError("The sum of training and validation set lengths exceeds the total data length.")
            x_train[key] = data[:self.ntrain, :]
            x_valid[key] = data[-self.nvalid:, :]

        for key, data in self.y_data.items():
            if self.ntrain + self.nvalid > data.shape[0] and reerror:
                raise OverflowError("The sum of training and validation set lengths exceeds the total data length.")
            y_train[key] = data[:self.ntrain, :]
            y_valid[key] = data[-self.nvalid:, :]

        freq_train = self.freq_data[:self.ntrain, :]
        freq_valid = self.freq_data[-self.nvalid:, :]

        # Merge tensors from dictionaries
        x_train_merged = kit.merge_tensors(x_train)
        x_valid_merged = kit.merge_tensors(x_valid)
        y_train_merged = kit.merge_tensors(y_train)
        y_valid_merged = kit.merge_tensors(y_valid)

        # Append grid data if specified
        if grid:
            grid_train = self.grid.repeat([x_train_merged.shape[0], 1, 1])
            x_train_merged = torch.cat((x_train_merged, grid_train), dim=-1)
            grid_valid = self.grid.repeat([x_valid_merged.shape[0], 1, 1])
            x_valid_merged = torch.cat((x_valid_merged, grid_valid), dim=-1)

            zeros_train = torch.zeros(freq_train.shape[0], freq_train.shape[1], 1)
            freq_train = torch.cat((freq_train, zeros_train), dim=-1)
            zeros_valid = torch.zeros(freq_valid.shape[0], freq_valid.shape[1], 1)
            freq_valid = torch.cat((freq_valid, zeros_valid), dim=-1)

        # Rearrange dimensions to (batch, in_channels, mode_in_dim)
        x_train_merged = x_train_merged.permute(0, 2, 1)
        x_valid_merged = x_valid_merged.permute(0, 2, 1)
        y_train_merged = y_train_merged.permute(0, 2, 1)
        y_valid_merged = y_valid_merged.permute(0, 2, 1)
        freq_train = freq_train.permute(0, 2, 1)
        freq_valid = freq_valid.permute(0, 2, 1)

        return x_train_merged, x_valid_merged, y_train_merged, y_valid_merged, freq_train, freq_valid

    def gen_loaders(self, reerror=True, grid=True):
        # Split data into training and validation sets
        x_train, x_valid, y_train, y_valid = {}, {}, {}, {}
        for key, data in self.x_data.items():
            if self.ntrain + self.nvalid > data.shape[0] and reerror:
                raise OverflowError("The sum of training and validation set lengths exceeds the total data length.")
            x_train[key] = data[:self.ntrain, :]
            x_valid[key] = data[-self.nvalid:, :]

        for key, data in self.y_data.items():
            if self.ntrain + self.nvalid > data.shape[0] and reerror:
                raise OverflowError("The sum of training and validation set lengths exceeds the total data length.")
            y_train[key] = data[:self.ntrain, :]
            y_valid[key] = data[-self.nvalid:, :]

        freq_train = self.freq_data[:self.ntrain, :]
        freq_valid = self.freq_data[-self.nvalid:, :]

        # Merge tensors from dictionaries
        x_train_merged = kit.merge_tensors(x_train)
        x_valid_merged = kit.merge_tensors(x_valid)
        y_train_merged = kit.merge_tensors(y_train)
        y_valid_merged = kit.merge_tensors(y_valid)

        # Append grid data if specified
        if grid:
            grid_train = self.grid.repeat([x_train_merged.shape[0], 1, 1])
            x_train_merged = torch.cat((x_train_merged, grid_train), dim=-1)
            grid_valid = self.grid.repeat([x_valid_merged.shape[0], 1, 1])
            x_valid_merged = torch.cat((x_valid_merged, grid_valid), dim=-1)

            zeros_train = torch.zeros(freq_train.shape[0], freq_train.shape[1], 1)
            freq_train = torch.cat((freq_train, zeros_train), dim=-1)
            zeros_valid = torch.zeros(freq_valid.shape[0], freq_valid.shape[1], 1)
            freq_valid = torch.cat((freq_valid, zeros_valid), dim=-1)

        # Rearrange dimensions to (batch, in_channels, mode_in_dim)
        x_train_merged = x_train_merged.permute(0, 2, 1)
        x_valid_merged = x_valid_merged.permute(0, 2, 1)
        y_train_merged = y_train_merged.permute(0, 2, 1)
        y_valid_merged = y_valid_merged.permute(0, 2, 1)
        freq_train = freq_train.permute(0, 2, 1)
        freq_valid = freq_valid.permute(0, 2, 1)

        # Create TensorDatasets for training and validation
        train_dataset = TensorDataset(x_train_merged, freq_train, y_train_merged)
        valid_dataset = TensorDataset(x_valid_merged, freq_valid, y_valid_merged)

        # Create DataLoaders for training and validation
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        valid_loader = DataLoader(valid_dataset, batch_size=self.batch_size, shuffle=False)

        return train_loader, valid_loader
