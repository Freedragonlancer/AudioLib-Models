# AudioLib-Models/prepare.py
"""Produce training rows and a disjoint evaluation set from one immutable CC0 snapshot."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import soxr
import torch
from transformers import ClapFeatureExtractor
from export_style128 import digest, Style128, WEIGHTS, CONFIG

DIGESTS = {
    "bank-sfx-v1.zip": "5dbfbfc6a2467437c93d48d65cd25ac27734c87340a359a84634afe0cdf32ea8",
    "manifest.json": "cf92021b98e38b3d81ff564b56057d2647c9cf770b84bbb38a226f9931107c1e",
    "CREDITS.csv": "4968bbccfaddf8000db4157aa2928b1f4d488be692319d2f31c42f399f7bed6d",
}
PRE = "9739f58296aa6f9ac18008fd0150fb2649bc554985fbde86d0a4041c882ac753"


def split(row):
    # Group Freesound uploads by creator and numbered one-shots by family.
    src = row["source"].split(" https://")[0]
    if not src.startswith("Freesound "):
        src += "/" + re.sub(r"[\s_-]*\d+$", "", row["name"].lower())
    return "test" if int(hashlib.sha256(src.encode()).hexdigest(), 16) % 5 == 0 else "train"


def samples(folder):
    for name, sha in DIGESTS.items():
        if digest(folder / name) != sha:
            raise ValueError(f"Unverified input {name}")
    manifest = (folder / "manifest.json").read_bytes()
    rows = json.loads(manifest)
    with (folder / "CREDITS.csv").open(encoding="utf8", newline="") as f:
        credits = list(csv.DictReader(f))
    with ZipFile(folder / "bank-sfx-v1.zip") as archive:
        if len(rows) != 1946 or archive.read("manifest.json") != manifest:
            raise ValueError("Unexpected bank version")
        seen = set()
        for i, (r, credit) in enumerate(zip(rows, credits, strict=True), 1):
            if r["license"] != "CC0-1.0" or r["file"] != f"{i:05d}.flac" or r["id"] != i:
                raise ValueError(f"Missing CC0 or unexpected ID at {i}")
            if any(str(r[k]) != credit[k] for k in ("license", "file", "id", "source", "category", "name")):
                raise ValueError(f"Conflicting credits at {i}")
            data = archive.read(r["file"])
            x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            if sr != 44100 or not 0 < len(x) <= 10 * sr or not np.isfinite(x).all():
                raise ValueError(f"Unexpected audio at {i}")
            mono = x.mean(1)
            if mono @ mono < 0.1 * (x[:, 0] @ x[:, 0]):
                mono = x[:, 0]
            key = hashlib.sha256(mono.astype("<f4").tobytes()).digest()
            if key in seen:
                continue
            seen.add(key)
            yield (i, split(r), r["category"], r["license"], hashlib.sha256(data).hexdigest()), \
                soxr.resample(mono, sr, 48000)[:480000]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, sha in (("config.json", CONFIG), ("pytorch_model.bin", WEIGHTS), ("preprocessor_config.json", PRE)):
        if digest(args.source / name) != sha:
            raise ValueError(f"Unverified encoder input {name}")
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(1)
    np.random.seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = Style128(args.source, np.zeros(2880), np.empty((2880, 0))).eval().to(device)
    fe = ClapFeatureExtractor.from_pretrained(str(args.source), local_files_only=True)
    info, rows, batch = [], [], []

    def infer():
        inp = fe(batch, sampling_rate=48000, return_tensors="pt", truncation="rand_trunc", padding="repeatpad")
        rows.append(encoder.pooled(inp.input_features.to(device)).cpu().numpy())
        batch.clear()

    for meta, audio in samples(args.bank):
        info.append(meta)
        batch.append(audio)
        if len(batch) == 16:
            infer()
            if len(info) % 256 == 0:
                print(len(info), device, flush=True)
    if batch:
        infer()
    with (args.out / "split.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["bank_id", "split", "category", "license", "flac_sha256"])
        w.writerows(info)
    features = np.concatenate(rows)
    for name in ("train", "test"):
        x = features[[r[1] == name for r in info]]
        if not np.isfinite(x).all() or x.shape[1] != 2880:
            raise ValueError("Invalid features")
        np.save(args.out / name, x, allow_pickle=False)
        print(name, x.shape, digest(args.out / (name + ".npy")))


if __name__ == "__main__":
    main()
