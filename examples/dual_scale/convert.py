"""Convert one safetensors Linear weight with logical HiF fields into packed MXFP4."""

import argparse

from safetensors.torch import load_file, save_file

from auto_round.data_type.hifloat import convert, decode_hif4, decode_hif8, to_mxfp8

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="uint8 data (HiF8), or data, e6m2, e1_8, e1_16 (HiF4)")
    parser.add_argument("target")
    parser.add_argument(
        "--group", type=int, default=64, help="0 plain MX, -1 tensor, 64 reuse HiF4 scale as a candidate"
    )
    parser.add_argument("--search", type=int, default=8, help="0 RTN, positive number of scale candidates")
    parser.add_argument("--target-format", choices=["fp4", "e4m3", "e5m2"], default="fp4")
    args = parser.parse_args()
    fields = load_file(args.source)
    samples = fields.pop("activations", None)
    if args.target_format == "fp4":
        convert(fields, args.group, args.search, samples).save(args.target)
    else:
        import torch

        w = decode_hif4(**fields)[0] if "e6m2" in fields else decode_hif8(**fields)
        data, scale = to_mxfp8(w, torch.float8_e4m3fn if args.target_format == "e4m3" else torch.float8_e5m2)
        save_file({"data": data, "e8m0": scale}, args.target, metadata={"format": args.target_format, "block": "32"})
