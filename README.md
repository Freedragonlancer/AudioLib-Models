# AudioLib Models

[Style 128 CC0 v1.0.0 · Download ONNX](https://github.com/Freedragonlancer/AudioLib-Models/releases/download/style128-cc0-v1.0.0/style128.onnx) · [SHA-256](https://github.com/Freedragonlancer/AudioLib-Models/releases/download/style128-cc0-v1.0.0/style128.onnx.sha256) · [Model card and results](MODEL_CARD.md)

[AudioLib Explorer](https://github.com/Freedragonlancer/AudioLib-Explorer) 的可选音色检索模型。文件为 58,365,325 字节，约 55.66 MiB，模型与脚本按 Apache-2.0 分发。CC0 指本次用于拟合投影的音效。模型包不含 ONNX Runtime，客户端推理无须 Python。

**版本要求**　仅适用于识别下列模型哈希的客户端和服务器。已发布的 AudioLib Explorer 1.7.1 使用旧模型，无法加载此文件。下载本模型不会升级应用程序。

1. 在支持这一版模型的客户端打开「以声搜声 → 管理索引 → 下载并安装」。也可以下载上方文件并选择「导入模型…」。只需要在执行推理的客户端安装模型。
2. 已有 DSP 384 索引时，使用「仅补建 Style」对代表片段重新编码。旧版 Style 向量与本版不能混搜，请分别保留。切换前确认有足够的磁盘空间和访问音频的权限。
3. 原有客户端和服务器可继续使用匹配的旧模型及其索引。请勿把新文件覆盖到旧目录。新旧模型字节数相同，须核对 SHA-256。

## Use with AudioLib Explorer

This is an optional audio-to-audio encoder. Use client and server builds that recognize the exact digest below. **The released 1.7.1 application cannot load this model.** Model releases are independent of application releases. Keep your existing model and index for rollback.

```text
7906cf29227ad18b7a67e834021ae96fb240cba81845fab6d2e4fd36c8961086  style128.onnx
```

On a compatible client, open the timbre index manager and install automatically or import the verified file. Use a separate directory and re-encode only the Style channel from the existing DSP representatives. The server requires no GPU. See the [model card](MODEL_CARD.md) for input details, measurements, limits and the difference between the two coordinate systems.

## Reproduce the projection

Use a clean research environment. The reference export used Python 3.13, PyTorch 2.10.0 with CUDA 12.8, Transformers 5.1.0, NumPy 2.5.5, SoundFile 0.13.1, soxr 0.5.0.post1 and ONNX 1.20.1. Evaluation used ONNX Runtime 1.23.0 on CPU.

1. From the pinned [CLAP checkpoint](https://huggingface.co/laion/clap-htsat-unfused/tree/8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a) place `config.json`, `preprocessor_config.json` and `pytorch_model.bin` in `base/`.
2. From the pinned [bank-sfx snapshot](https://huggingface.co/datasets/Jacob121294/bank-sfx/tree/22dc2d7a7c2ff62e53a0cdbd881b533335f7dbae) place `bank-sfx-v1.zip`, `manifest.json` and `CREDITS.csv` in `bank/`. Keep the archive intact.
3. Run the following commands. The first step verifies all inputs and checks the CC0 entries. Compare the generated split with [split.csv](split.csv) before fitting. The export command refuses to overwrite a file.

```sh
python prepare.py base bank out
git diff --no-index --exit-code split.csv out/split.csv
python export_style128.py base out/rebuilt.onnx --features out/train.npy
```

The reference `out/train.npy` digest was `73d7c6b04071b7017e2e29d23f09b5dbcf9e6f4545494b28885b68305cb5a37d`. GPU kernels, numerical libraries, eigenvector signs and ONNX exporters may change the resulting bytes. Never use a rebuilt encoder with an existing index unless the full digest matches. To reproduce the public held-out score, place the released ONNX in the current directory and run the command below.

```sh
python evaluate.py base bank style128.onnx
```

Expected CPU result for 388 eligible queries is 179 hits at one, 223 at three and 296 at ten. The remaining evaluation item is the only one in its category.

## License

Read [LICENSE](LICENSE) and [NOTICE](NOTICE) for Apache-2.0 terms, attribution and modifications. See the [source credits](https://huggingface.co/datasets/Jacob121294/bank-sfx/blob/22dc2d7a7c2ff62e53a0cdbd881b533335f7dbae/CREDITS.csv) for the CC0 adaptation audio. No audio or ONNX runtime binaries are included in the repository.
