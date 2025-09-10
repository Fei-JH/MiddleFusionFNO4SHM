# -*- coding: utf-8 -*-
"""
Created on Wed Feb  5 15:02:15 2025 (JST)

@author: Jinghao FEI
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.common_modules import FourierLayer

# Middle Fusion Fourier Neural Operator (MF-FNO)
class MFFNO(nn.Module):
    def __init__(self, in_channels, mode_length, freq_length, embed_dim, fno_modes, fno_layers, out_channels):
        """
        MF-FNO (Middle Fusion Fourier Neural Operator)
        Args:
          in_channels: Number of tokens in the input
          mode_length: Last dimension of mode input (includes positional encoding)
          freq_length: Dimension of frequency input (always 1)
          embed_dim: Embedding dimension
          fno_modes: Fourier modes for FNO layers
          fno_layers: Number of FNO layers
          out_channels: Output dimension
        """
        super(MFFNO, self).__init__()
        self.mode_embed = nn.Linear(in_channels, embed_dim)
        self.freq_lift = nn.Linear(freq_length, mode_length)
        self.freq_embed = nn.Linear(in_channels, embed_dim)
        self.fno_layers = nn.ModuleList([FourierLayer(fno_modes, embed_dim) for _ in range(fno_layers)])
        self.output_layer1 = nn.Linear(embed_dim, embed_dim // 2)
        self.output_layer2 = nn.Linear(embed_dim // 2, out_channels)

    def forward(self, mode_shapes, frequencies):
        """
        Forward pass for MF-FNO.
        Args:
          mode_shapes: Input tensor representing mode shapes
          frequencies: Input tensor representing frequencies
        Returns:
          Output tensor after applying the MF-FNO model
        """
        mode_emb = F.gelu(self.mode_embed(mode_shapes.transpose(1, 2)))
        freq_lifted = self.freq_lift(frequencies)
        freq_emb = F.gelu(self.freq_embed(freq_lifted.transpose(1, 2))).transpose(1, 2)
        fused = mode_emb + freq_emb
        x = fused
        for layer in self.fno_layers:
            x = F.gelu(layer(x))
        x = x.transpose(1, 2)
        x = self.output_layer1(x)
        return self.output_layer2(x)

# MF-FNO with concatenation-based fusion
class MFFNO_concat(MFFNO):
    def __init__(self, in_channels, mode_length, freq_length, embed_dim, fno_modes, fno_layers, out_channels):
        """
        MF-FNO with concatenation-based fusion.
        Args:
          in_channels: Number of tokens in the input
          mode_length: Last dimension of mode input (includes positional encoding)
          freq_length: Dimension of frequency input (always 1)
          embed_dim: Embedding dimension
          fno_modes: Fourier modes for FNO layers
          fno_layers: Number of FNO layers
          out_channels: Output dimension
        """
        super().__init__(in_channels, mode_length, freq_length, embed_dim, fno_modes, fno_layers, out_channels)
        self.fusion_layer = nn.Linear(embed_dim * 2, embed_dim)

    def forward(self, mode_shapes, frequencies):
        """
        Forward pass for MF-FNO with concatenation-based fusion.
        Args:
          mode_shapes: Input tensor representing mode shapes
          frequencies: Input tensor representing frequencies
        Returns:
          Output tensor after applying the MF-FNO model with concatenation-based fusion
        """
        mode_emb = F.gelu(self.mode_embed(mode_shapes.transpose(1, 2))).transpose(1, 2)
        freq_lifted = self.freq_lift(frequencies)
        freq_emb = F.gelu(self.freq_embed(freq_lifted.transpose(1, 2))).transpose(1, 2)
        fused = torch.cat([mode_emb, freq_emb], dim=1)
        fused = F.gelu(self.fusion_layer(fused.transpose(1, 2))).transpose(1, 2)
        x = fused
        for layer in self.fno_layers:
            x = F.gelu(layer(x))
        x = x.transpose(1, 2)
        x = self.output_layer1(x)
        return self.output_layer2(x)

# Simplified EF-FNO with direct concatenation
class EFFNO_simple(nn.Module):
    def __init__(self, in_channels, mode_length, freq_length, embed_dim, fno_modes, fno_layers, out_channels):
        """
        Simplified EF-FNO
        Args:
          in_channels: Number of tokens in the input
          mode_length: Last dimension of mode input (includes positional encoding)
          freq_length: Dimension of frequency input (always 1)
          embed_dim: Embedding dimension
          fno_modes: Fourier modes for FNO layers
          fno_layers: Number of FNO layers
          out_channels: Output dimension
        """
        super(EFFNO_simple, self).__init__()
        self.fused_dim = mode_length + freq_length
        self.fused_embed = nn.Linear(self.fused_dim, mode_length)
        self.fused_embed2 = nn.Linear(in_channels, embed_dim)
        self.fno_layers = nn.ModuleList([FourierLayer(fno_modes, embed_dim) for _ in range(fno_layers)])
        self.output_layer1 = nn.Linear(embed_dim, embed_dim // 2)
        self.output_layer2 = nn.Linear(embed_dim // 2, out_channels)

    def forward(self, mode_shapes, frequencies):
        fused = torch.cat([mode_shapes, frequencies], dim=-1)
        fused_emb = F.gelu(self.fused_embed(fused))
        fused_emb = F.gelu(self.fused_embed2(fused_emb.transpose(1, 2))).transpose(1, 2)
        x = fused_emb
        for layer in self.fno_layers:
            x = F.gelu(layer(x))
        x = x.transpose(1, 2)
        x = self.output_layer1(x)
        return self.output_layer2(x)
