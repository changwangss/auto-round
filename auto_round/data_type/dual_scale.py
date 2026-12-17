# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Reference weight-only MXFP4 with optional FP32 outer scales. K is last."""

from dataclasses import dataclass

import torch
from safetensors.torch import load_file, save_file

LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def pack(code):
    return code[..., ::2] | (code[..., 1::2] << 4)


def unpack(data):
    return torch.stack((data & 15, data >> 4), -1).flatten(-2)


@dataclass
class Packed:
    data: torch.Tensor
    e8m0: torch.Tensor
    outer: torch.Tensor
    group: int

    def decode(self):
        codes = unpack(self.data)
        values = codes.new_tensor(LEVELS, dtype=torch.float32)[(codes & 7).long()]
        values = torch.where(codes >= 8, -values, values)
        scale = torch.exp2(self.e8m0.float() - 127)
        if self.group:
            scale = (scale.reshape(self.outer.numel(), -1) * self.outer.reshape(-1, 1)).reshape_as(scale)
        return (values.unflatten(-1, (-1, 32)) * scale.unsqueeze(-1)).flatten(-2)

    def save(self, path):
        save_file(
            dict(data=self.data, e8m0=self.e8m0, outer=self.outer, group=torch.tensor(self.group)),
            str(path),
            metadata={"format": "dual-mxfp4-reference-v1", "packing": "even-low", "block": "32"},
        )

    @classmethod
    def load(cls, path):
        fields = load_file(str(path))
        return cls(fields["data"], fields["e8m0"], fields["outer"], int(fields["group"]))


def _round(x):
    """Nearest even E2M1 with saturation. Spacing doubles at 2 and 4."""
    return torch.where(x < 2, (2 * x).round() / 2, torch.where(x < 4, x.round(), (x / 2).round().clamp_max(3) * 2))


@torch.no_grad()
def quantize(weight, group=128, search=0, outer=None, importance=None):
    """group=0 for plain MX, -1 for tensor, positive for contiguous K groups.

    search=0 uses RTN with a no-overflow exponent. Otherwise also try the
    adjacent smaller exponent and search log2 phases over one octave.
    importance is optional per-input-channel mean squared activation.
    """
    if weight.ndim != 2 or not weight.numel() or weight.shape[1] % 32 or group < -1 or search < 0:
        raise ValueError("Expected nonempty [N,K], K divisible by 32, valid group and search")
    n, k = weight.shape
    if group > 0 and (group % 32 or k % group):
        raise ValueError("Outer groups must contain whole blocks and divide K")
    if not torch.isfinite(weight).all():
        raise ValueError("Nonfinite weights")
    width = weight.numel() if group == -1 else group or 32
    x = weight.float().abs().reshape(-1, width // 32, 32)
    peak = x.amax(-1, keepdim=True) / 6
    cost = 1 if importance is None else importance.expand_as(weight).reshape_as(x)
    if outer is not None:
        if not group or outer.numel() != x.size(0) or not ((outer > 0) & torch.isfinite(outer)).all():
            raise ValueError("Expected one positive finite scale per outer group")
        initial = outer.to(x).reshape(-1, 1, 1)
    elif group:
        initial = peak.amax(1, keepdim=True)
        initial = torch.where(initial > 0, initial, 1.0)
    else:
        initial = x.new_ones(())
    best = best_q = best_exp = best_s = None
    for i in range(1 + (search if group else 0)):
        s = initial if i == 0 else torch.full_like(initial, 2 ** ((i - 1) / search))
        exp = (peak / s).log2().ceil().clamp(-127, 127)
        scale = s * torch.exp2(exp)
        normalized = x / scale
        q = _round(normalized)
        if search:
            alt = _round(normalized * 2)
            err = ((x - q * scale).square() * cost).sum(-1, keepdim=True)
            other = ((x - alt * (scale * 0.5)).square() * cost).sum(-1, keepdim=True)
            use = (other < err) & (exp > -127)
            exp = exp - use.float()
            q = torch.where(use, alt, q)
            loss = torch.where(use, other, err).sum(1, keepdim=True)
            if best is not None:
                better = loss < best
                q = torch.where(better, q, best_q)
                exp = torch.where(better, exp, best_exp)
                s = torch.where(better, s, best_s)
                loss = torch.minimum(loss, best)
            best = loss
        best_q, best_exp, best_s = q, exp, s
    code = torch.where(best_q < 2, best_q * 2, torch.where(best_q < 4, best_q + 2, best_q / 2 + 4)).byte().reshape(n, k)
    code |= (weight < 0).byte() << 3
    scales = best_s.reshape(n, -1) if group > 0 else best_s.reshape(1)
    return Packed(pack(code), (best_exp + 127).byte().reshape(n, -1), scales.contiguous(), group)
