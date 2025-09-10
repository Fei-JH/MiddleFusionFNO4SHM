# -*- coding: utf-8 -*-
"""
Created on Tue Oct  1 17:08:20 2024 (JST)

@author: Jinghao FEI
"""

import torch

class R2:
    def __init__(self, size_average=True, reduction=True, epsilon=1e-8):
        """
        Initialize the R2 class.

        Args:
        - size_average (bool): Whether to average the error.
        - reduction (bool): Whether to apply reduction (mean or sum).
        - epsilon (float): Small constant to avoid division by zero.
        """
        self.epsilon = epsilon
        self.size_average = size_average
        self.reduction = reduction

    def __call__(self, predicted, actual):
        """
        Compute the coefficient of determination (R^2).

        Args:
        - predicted (torch.Tensor): Predicted values, shape [batch_size, length].
        - actual (torch.Tensor): Actual values, shape [batch_size, length].

        Returns:
        - r2 (torch.Tensor): R^2 value.
        """
        assert predicted.shape == actual.shape, "Predicted and actual values must have the same shape"

        y_mean = torch.mean(actual, dim=1, keepdim=True)
        ss_res = torch.sum((actual - predicted) ** 2, dim=1)
        ss_tot = torch.sum((actual - y_mean) ** 2, dim=1) + self.epsilon
        r2 = 1 - (ss_res / ss_tot)

        if self.reduction:
            return torch.mean(r2) if self.size_average else torch.sum(r2)
        return r2
