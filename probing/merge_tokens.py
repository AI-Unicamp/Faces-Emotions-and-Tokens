#!/usr/bin/env python3
"""
Merge the per-split token files ({train,val,test}_utt2speech_token.pt) produced by
extract_speechtokenizer_tokens.py or extract_wavtokenizer_tokens.py into a single
utt2speech_token_all.pt file, as expected by general_probing.py.

Usage:
    python merge_tokens.py --input_dir speechtokenizer_tokens \
        --output extracted_tokens/speechtokenizer/utt2speech_token_all.pt
"""
import argparse
from pathlib import Path

import torch


def main(args):
    input_dir = Path(args.input_dir)
    merged = {}
    counts = {}
    for split in ("train", "val", "test"):
        split_file = input_dir / f"{split}_utt2speech_token.pt"
        split_tokens = torch.load(split_file)
        counts[split] = len(split_tokens)
        merged.update(split_tokens)

    print(f"Total: {len(merged)} (train={counts['train']}, val={counts['val']}, test={counts['test']})")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, output_path)
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge per-split token files into a single file")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory containing {train,val,test}_utt2speech_token.pt")
    parser.add_argument("--output", type=str, required=True,
                        help="Output path for the merged utt2speech_token_all.pt")
    main(parser.parse_args())
