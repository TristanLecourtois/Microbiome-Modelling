"""
fetch_checkpoint.py - Download the pretrained Susagi encoder from HuggingFace
(basilboy/microbiome-model) into data/model/, independent of the slow Zenodo zip.

Files in the HF repo: large-notext.pt (DNA-only, main), large-text.pt,
small-notext.pt, small-text.pt. Default = large-notext.pt.

Usage:
    python scripts/jepa/fetch_checkpoint.py            # large-notext.pt
    python scripts/jepa/fetch_checkpoint.py --which small-notext.pt
"""

import argparse
import os
import sys
import urllib.request

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

REPO = "basilboy/microbiome-model"
BASE = f"https://huggingface.co/{REPO}/resolve/main"


def download(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"downloading {url}\n      -> {dest}")
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                pct = 100 * done / total
                print(f"\r  {done/1e6:7.1f}/{total/1e6:.1f} MB ({pct:4.1f}%)", end="", flush=True)
    print("\n  done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="large-notext.pt",
                    choices=["large-notext.pt", "large-text.pt", "small-notext.pt", "small-text.pt"])
    ap.add_argument("--out-dir", default="data/model")
    ap.add_argument("--verify", action="store_true", help="load it and print inferred dims")
    args = ap.parse_args()

    dest = os.path.join(args.out_dir, args.which)
    if not os.path.exists(dest):
        download(f"{BASE}/{args.which}", dest)
    else:
        print(f"already present: {dest}")

    if args.verify:
        import torch
        from scripts.jepa.jepa import infer_encoder_dims
        ckpt = torch.load(dest, map_location="cpu")
        sd = ckpt.get("model_state_dict", ckpt)
        print("inferred encoder dims:", infer_encoder_dims(sd))

    print(f"\nUse it with:  --checkpoint {dest}")


if __name__ == "__main__":
    main()
