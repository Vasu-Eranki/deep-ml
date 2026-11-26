import torch
import torch.nn as nn


def build_rope_cache(seq_len, head_dim, base=10000.0):
    frequencies= torch.arange(0,head_dim,2)/head_dim #inv_freq = 1 / (base ** (arange(0, head_dim, 2) / head_dim))
    inverse_frequency = 1/base**frequencies #theta = outer(arange(seq_len), inv_freq)  -> (seq_len, head_dim // 2)
    positions = torch.arange(0,seq_len,1)
    theta = torch.outer(positions,inverse_frequency) #return (cos(theta), sin(theta))
    return (torch.cos(theta),torch.sin(theta))


def apply_rope(x, cos, sin):
    d = int(cos.shape[1])
    x1 = x[...,:d] #split x into halves x1, x2 along the last dim
    x2 = x[...,d:]
    rotated = torch.cat([-x2,x1],axis=-1) #rotated = cat(-x2, x1)
    cosine = torch.cat([cos,cos],axis=-1).unsqueeze(0).unsqueeze(0)
    sine = torch.cat([sin,sin],axis=-1).unsqueeze(0).unsqueeze(0)
    return x*cosine+rotated*sine #return x * cat(cos, cos) + rotated * cat(sin, sin)