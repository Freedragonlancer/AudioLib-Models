# AudioLib-Models/export_style128.py
"""Offline research export for Style 128. AudioLib clients load the resulting ONNX directly."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn
from transformers import ClapAudioModelWithProjection

WEIGHTS = "1cd3c601bc4afe0fa87be3de4c13dd2cfadd249fac1e29acf74a9b296c3219bb"
CONFIG = "9efb9557bc804f2ca6e394486af2e45dfed0b18554909735a99c6220b84e4288"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def projection(args):
    x = np.load(args.features, allow_pickle=False)
    if x.ndim != 2 or x.shape[1] != 2880 or x.shape[0] < 129 or not np.isfinite(x).all():
        raise ValueError("Expected at least 129 rows of finite 2880-D features")
    center = x.mean(0)
    x = x - center
    _, u = np.linalg.eigh(x @ x.T)
    w = u[:, -128:].T @ x
    w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-10)
    return center, w.T


class Style128(nn.Module):
    """Modified CLAP audio-only encoder with multi-layer pooling and a fixed PCA head."""

    def __init__(self, source, center, projection):
        super().__init__()
        self.net, info = ClapAudioModelWithProjection.from_pretrained(
            source, local_files_only=True, weights_only=True, output_loading_info=True,
            attn_implementation="eager", use_safetensors=False)
        if info["missing_keys"] or info.get("mismatched_keys"):
            raise RuntimeError("Incomplete upstream audio encoder")
        self.register_buffer("center", torch.tensor(center, dtype=torch.float32))
        self.register_buffer("projection", torch.tensor(projection, dtype=torch.float32))

    def pooled(self, x):
        def norm(a):
            return a / torch.linalg.vector_norm(a, dim=1, keepdim=True).clamp_min(1e-8)
        h = self.net(input_features=x, output_hidden_states=True).hidden_states
        layers = []
        for activ in h[:4]:
            z = activ.float().flatten(2)
            layers.extend([norm(z.mean(2)), norm(z.std(2))])
        return norm(torch.cat(layers, dim=1))

    def forward(self, x):
        embedding = self.pooled(x)
        return (embedding - self.center) @ self.projection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local upstream CLAP directory")
    parser.add_argument("output", type=Path, help="New ONNX path")
    parser.add_argument("--features", required=True, type=Path, help="Fit new PCA using authorized .npy data")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if digest(args.source / "config.json") != CONFIG or digest(args.source / "pytorch_model.bin") != WEIGHTS:
        raise ValueError("Unexpected upstream files")
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    model = Style128(args.source, *projection(args)).eval()
    torch.manual_seed(1)
    example = torch.randn(1, 1, 1001, 64)
    model(example)
    torch.onnx.export(model, (example,), str(args.output), dynamo=False, opset_version=17,
                      input_names=["mel"], output_names=["style"], do_constant_folding=True)
    onnx.checker.check_model(str(args.output))
    sha = digest(args.output)
    print(sha)


if __name__ == "__main__":
    main()
