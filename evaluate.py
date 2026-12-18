# AudioLib-Models/evaluate.py
"""Measure held-out category retrieval via the public ONNX on CPU."""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import ClapFeatureExtractor
from prepare import samples, digest, PRE

MODEL = "7906cf29227ad18b7a67e834021ae96fb240cba81845fab6d2e4fd36c8961086"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument("model", type=Path)
    args = p.parse_args()
    if digest(args.model) != MODEL or digest(args.source / "preprocessor_config.json") != PRE:
        raise ValueError("Unexpected model or frontend")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.model), opt, providers=["CPUExecutionProvider"])
    fe = ClapFeatureExtractor.from_pretrained(str(args.source), local_files_only=True)
    labels, vectors = [], []
    for row, audio in samples(args.bank):
        if row[1] == "test":
            mel = fe([audio], sampling_rate=48000, return_tensors="np",
                     truncation="rand_trunc", padding="repeatpad").input_features
            vectors.append(session.run(["style"], {"mel": mel.astype(np.float32)})[0][0])
            labels.append(row[2])
    z = np.stack(vectors)
    if z.shape != (389, 128) or not np.isfinite(z).all() or np.any(np.linalg.norm(z, axis=1) == 0):
        raise ValueError("Invalid model output")
    z = np.rint(z * 127 / np.abs(z).max(1, keepdims=True))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    scores = z @ z.T
    np.fill_diagonal(scores, -10)
    labels = np.asarray(labels)
    relevant = labels[np.argsort(-scores, axis=1)[:, :-1]] == labels[:, None]
    valid = relevant[relevant.any(1)]
    rank = 1 + valid.argmax(1)
    print("Queries", len(valid), "Excluded singletons", len(labels) - len(valid))
    for k in (1, 3, 10):
        print("Hit@", k, int((rank <= k).sum()))
    print("MRR", round(float((1 / rank).mean()), 5))


if __name__ == "__main__":
    main()
