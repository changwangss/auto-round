# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Decode logical HiFloat fields. Vendor shard names and tiling belong in the importer."""

import torch

from .dual_scale import quantize, unpack


def _hif8(code):
    """Default dot prefix and sign-magnitude exponent (arXiv 2409.16626, tables 2–4)."""
    sign = -1 if code & 128 else 1
    value = code & 127
    if value == 0:
        return 0.0 if sign > 0 else float("nan")
    if value == 111:
        return sign * float("inf")
    if value < 8:
        return sign * 2.0 ** (value - 23)
    if value < 16:
        return sign * (1 + (value & 7) / 8)
    # Dot prefixes 001, 01, 10, 11 leave 1..4 exponent bits.
    d = 1 + value // 32
    m = min(3, 5 - d)
    field = value >> m
    hidden = 1 << (d - 1)
    exponent = hidden + (field & (hidden - 1))
    if field & hidden:
        exponent = -exponent
    return sign * 2.0**exponent * (1 + (value % (1 << m)) / (1 << m))


def decode_hif8(data):
    if data.dtype != torch.uint8:
        raise ValueError("Expected raw HiF8 bytes")
    lut = torch.tensor([_hif8(i) for i in range(256)], device=data.device, dtype=torch.float32)
    return lut[data.long()]


def decode_hif4(data, e6m2, e1_8, e1_16):
    """Return FP32 W and reusable outer scales (arXiv 2602.11287).

    Each row holds K/64 groups. One group has 32 packed bytes (even low),
    one E6M2 byte, one E1_8 byte and two E1_16 bytes, earliest bit first.
    """
    if data.ndim != 2 or data.shape[1] % 32:
        raise ValueError("Expected [N,K/2] with K divisible by 64")
    n, g = data.shape[0], data.shape[1] // 32
    for field, channels in ((data, 32), (e6m2, 1), (e1_8, 1), (e1_16, 2)):
        if field.shape != (n, g * channels) or field.dtype != torch.uint8:
            raise ValueError("Invalid HiF4 field shape or dtype")
    scale = (1 + (e6m2 & 3).float() / 4) * torch.exp2((e6m2 >> 2).float() - 48)
    scale.masked_fill_(e6m2 == 255, float("nan"))

    def bits(field):
        offsets = torch.arange(8, device=data.device, dtype=torch.uint8)
        return ((field.unsqueeze(-1) >> offsets) & 1).flatten(1)

    exponent = bits(e1_8).repeat_interleave(8, 1) + bits(e1_16).repeat_interleave(4, 1)
    code = unpack(data)
    value = (code & 7).float() / 4
    value = torch.where(code >= 8, -value, value)
    return value * torch.exp2(exponent.float()) * scale.repeat_interleave(64, 1), scale


def convert(fields, group=128, search=8, activations=None):
    """Import one logical Linear weight. Optional calibration uses diagonal X.T @ X."""
    if "e6m2" in fields:
        weight, scale = decode_hif4(**fields)
    else:
        weight = decode_hif8(**fields)
        scale = None
    importance = None
    if activations is not None:
        if activations.shape[-1] != weight.shape[-1] or not activations.numel():
            raise ValueError("Expected calibration samples with last dimension K")
        importance = activations.to(weight).reshape(-1, weight.shape[1]).square().mean(0)
    return quantize(weight, group, search, outer=scale if group == 64 else None, importance=importance)


def to_mxfp8(weight, dtype=torch.float8_e4m3fn):
    """Return one raw FP8 byte per element and E8M0 bytes per 32 values."""
    if dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise ValueError("Expected E4M3FN or E5M2")
    if weight.ndim != 2 or weight.shape[1] % 32 or not torch.isfinite(weight).all():
        raise ValueError("Expected finite [N,K] with K divisible by 32")
    x = weight.float().unflatten(-1, (-1, 32))
    limit = torch.finfo(dtype).max
    exp = (x.abs().amax(-1) / limit).log2().ceil().clamp(-127, 127)
    data = (x / torch.exp2(exp).unsqueeze(-1)).clamp(-limit, limit).to(dtype)
    return data.flatten(-2).view(torch.uint8), (exp + 127).byte()
