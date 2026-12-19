import torch
import torch.nn as nn


class Add(nn.Module):
    def forward(self, x, y):
        return torch.add(x, y)


class Cat(nn.Module):
    def forward(self, tensors, dim=0):
        return torch.cat(tensors, dim=dim)
