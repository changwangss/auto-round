import pytest
import torch

from auto_round.data_type.dual_scale import Packed, quantize
from auto_round.data_type.hifloat import convert, decode_hif4, decode_hif8


@pytest.mark.parametrize("group", [0, -1, 64, 128, 256])
def test_search_and_roundtrip(tmp_path, group):
    w = torch.randn(3, 256, generator=torch.Generator().manual_seed(3))
    w[0] = 0
    packed = quantize(w, group, 8)
    assert packed.data.shape == (3, 128)
    assert packed.e8m0.shape == (3, 8)
    assert packed.outer.numel() == (768 // group if group > 0 else 1)
    restored = packed.decode()
    assert (restored - w).square().sum() <= (quantize(w, group).decode() - w).square().sum()
    path = tmp_path / "weight.safetensors"
    packed.save(path)
    assert torch.equal(Packed.load(path).decode(), restored)


def test_plain_and_ties():
    w = torch.tensor([[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.25, -0.75, 1.25, 1.75, 2.5, 3.5, 5, 6]]).repeat(1, 2)
    p = quantize(w, 0)
    assert p.e8m0.item() == 127
    assert p.data[0, :4].tolist() == [0x10, 0x32, 0x54, 0x76]
    assert p.decode()[0, 8:16].tolist() == [0, -1, 1, 2, 2, 4, 4, 6]
    with pytest.raises(ValueError):
        quantize(w, 128)


def test_hif4():
    fields = dict(
        data=torch.full((1, 32), 0xF4, dtype=torch.uint8),
        e6m2=torch.tensor([[193]], dtype=torch.uint8),
        e1_8=torch.tensor([[1]], dtype=torch.uint8),
        e1_16=torch.tensor([[1, 128]], dtype=torch.uint8),
    )
    w, s = decode_hif4(**fields)
    assert w[0, [0, 1, 4, 8, 60]].tolist() == [5, -8.75, 2.5, 1.25, 2.5]
    assert torch.equal(convert(fields, 64, 0).outer, s)
    assert convert(fields, 64, 8, torch.ones(2, 64)).decode().isfinite().all()
    fields["e6m2"].fill_(255)
    with pytest.raises(ValueError):
        convert(fields, 64)


def test_hif8():
    values = decode_hif8(torch.arange(256, dtype=torch.uint8))
    assert values[[0, 1, 7, 8, 16, 24, 32, 64, 110, 126]].tolist() == [
        0,
        2**-22,
        2**-16,
        1,
        2,
        0.5,
        4,
        16,
        32768,
        2**-15,
    ]
    assert torch.isnan(values[128]) and torch.isinf(values[111])
    assert torch.equal(values[1:128], -values[129:])
    assert convert({"data": torch.full((1, 128), 8, dtype=torch.uint8)}).decode().eq(1).all()


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_mxfp8(dtype):
    from auto_round.data_type.hifloat import to_mxfp8

    w = torch.tensor([0.0, 1.0, -2.0, 4.0]).repeat(2, 8)
    data, scale = to_mxfp8(w, dtype)
    assert torch.equal(data.view(dtype).float() * torch.exp2(scale.float() - 127), w)
