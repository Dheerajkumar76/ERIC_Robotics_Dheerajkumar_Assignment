"""Magnitude pruning of YOLO conv weights with torch.nn.utils.prune.

Global L1-unstructured pruning zeroes the smallest-magnitude weights across all conv
layers.  Note the honest trade-off: unstructured sparsity shrinks the *compressed* model
size but does not speed up dense GPU/CPU kernels on its own.  Real speed-ups need either
structured (channel) pruning, e.g. with the `torch-pruning` library, or a sparse runtime.
The benchmark records both so the report can show this.
"""
from __future__ import annotations

import gzip
import io
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


def conv_layers(model: nn.Module, skip_head: bool = True):
    mods = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    if skip_head:  # keep the detection head (last module) dense; it is small and sensitive
        last = max(int(n.split(".")[1]) for n, _ in mods if n.startswith("model."))
        mods = [(n, m) for n, m in mods if not n.startswith(f"model.{last}.")]
    return mods


def sparsity(model: nn.Module) -> float:
    total = zeros = 0
    for _, m in conv_layers(model, skip_head=False):
        total += m.weight.numel()
        zeros += int((m.weight == 0).sum())
    return zeros / max(total, 1)


def prune_yolo(weights: str, amount: float = 0.3, out_path: str | None = None) -> tuple[Path, dict]:
    from ultralytics import YOLO

    yolo = YOLO(weights)
    net = yolo.model
    before = sparsity(net)
    params = [(m, "weight") for _, m in conv_layers(net)]
    prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=amount)
    for m, name in params:
        prune.remove(m, name)  # make permanent (bake the mask into the weights)
    after = sparsity(net)

    out = Path(out_path or Path(weights).with_name(f"{Path(weights).stem}_pruned{int(amount * 100)}.pt"))
    yolo.save(str(out))
    info = {"amount": amount, "sparsity_before": round(before, 4), "sparsity_after": round(after, 4),
            "size_mb": round(out.stat().st_size / 1e6, 2), "gzip_size_mb": gzip_size_mb(net)}
    return out, info


def gzip_size_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save({k: v.half() for k, v in model.state_dict().items() if v.is_floating_point()}, buf)
    return round(len(gzip.compress(buf.getvalue(), compresslevel=6)) / 1e6, 2)
