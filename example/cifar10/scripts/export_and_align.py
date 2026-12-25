#!/usr/bin/env python3
"""PyTorch reference builder, weight exporter, numerical alignment & benchmark."""

import argparse
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

# Disable TF32 to keep strict IEEE FP32 alignment with InfiniTrain CUDA/cuBLAS.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


def make_divisible(v: float, divisor: int = 8) -> int:
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_ch, eps=1e-5, momentum=0.1)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(
            out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_ch, eps=1e-5, momentum=0.1)
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_ch, out_ch, kernel_size=1, stride=stride, padding=0, bias=False
                ),
                nn.BatchNorm2d(out_ch, eps=1e-5, momentum=0.1),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet18CIFAR(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        in_ch = int(cfg["stem_channels"])
        if cfg.get("cifar_stem", True):
            self.conv1 = nn.Conv2d(
                3, in_ch, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.maxpool = None
        else:
            self.conv1 = nn.Conv2d(
                3, in_ch, kernel_size=7, stride=2, padding=3, bias=False
            )
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(in_ch, eps=1e-5, momentum=0.1)
        self.relu = nn.ReLU(inplace=False)

        for idx, st in enumerate(cfg["stages"], start=1):
            blocks = []
            out_ch = int(st["out_channels"])
            blocks.append(BasicBlock(in_ch, out_ch, int(st["stride"])))
            in_ch = out_ch
            for _ in range(1, int(st["blocks"])):
                blocks.append(BasicBlock(in_ch, out_ch, 1))
            setattr(self, f"layer{idx}", nn.Sequential(*blocks))

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(1, -1)
        self.fc = nn.Linear(in_ch, int(cfg["num_classes"]), bias=True)
        self._num_stages = len(cfg["stages"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        if self.maxpool is not None:
            x = self.maxpool(x)
        for idx in range(1, self._num_stages + 1):
            x = getattr(self, f"layer{idx}")(x)
        x = self.flatten(self.avgpool(x))
        return self.fc(x)


def make_conv_bn_relu6(
    inp: int, oup: int, kernel_size: int, stride: int, padding: int, groups: int = 1
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            inp,
            oup,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        ),
        nn.BatchNorm2d(oup, eps=1e-5, momentum=0.1),
        nn.ReLU6(inplace=False),
    )


class InvertedResidual(nn.Module):
    def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int) -> None:
        super().__init__()
        self.use_res_connect = stride == 1 and inp == oup
        hidden_dim = int(round(inp * expand_ratio))
        layers: List[nn.Module] = []
        if expand_ratio != 1:
            layers.append(make_conv_bn_relu6(inp, hidden_dim, 1, 1, 0, 1))
        layers.append(
            make_conv_bn_relu6(hidden_dim, hidden_dim, 3, stride, 1, hidden_dim)
        )
        layers.append(
            nn.Conv2d(hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False)
        )
        layers.append(nn.BatchNorm2d(oup, eps=1e-5, momentum=0.1))
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2CIFAR(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        width_mult = float(cfg["width_mult"])
        input_ch = make_divisible(float(cfg["initial_channels"]) * width_mult)
        last_ch = (
            make_divisible(float(cfg["last_channels"]) * width_mult)
            if width_mult > 1.0
            else int(cfg["last_channels"])
        )
        stem_stride = 1 if cfg.get("cifar_stem", True) else 2
        features: List[nn.Module] = [
            make_conv_bn_relu6(3, input_ch, 3, stem_stride, 1, 1)
        ]
        for st in cfg["inverted_residual_setting"]:
            out_ch = make_divisible(float(st["c"]) * width_mult)
            for i in range(int(st["n"])):
                stride = int(st["s"]) if i == 0 else 1
                features.append(
                    InvertedResidual(input_ch, out_ch, stride, int(st["t"]))
                )
                input_ch = out_ch
        features.append(make_conv_bn_relu6(input_ch, last_ch, 1, 1, 0, 1))
        self.features = nn.Sequential(*features)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(1, -1)
        self.classifier = nn.Linear(last_ch, int(cfg["num_classes"]), bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.flatten(self.avgpool(x))
        return self.classifier(x)


def build_model(
    model_name: str, config_path: str, cifar_stem_override: int = -1
) -> nn.Module:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if cifar_stem_override in (0, 1):
        cfg["resnet18"]["cifar_stem"] = cifar_stem_override == 1
        cfg["mobilenet_v2"]["cifar_stem"] = cifar_stem_override == 1
    if model_name == "resnet18":
        return ResNet18CIFAR(cfg["resnet18"])
    if model_name == "mobilenet_v2":
        return MobileNetV2CIFAR(cfg["mobilenet_v2"])
    raise ValueError(f"Unsupported model: {model_name}")


def save_itvt(path: str, tensors: Dict[str, torch.Tensor]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"ITVT")
        f.write(struct.pack("<I", len(tensors)))
        for name, t in tensors.items():
            name_b = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_b)))
            f.write(name_b)
            t_cpu = t.detach().cpu().contiguous()
            if t_cpu.dtype == torch.int64:
                f.write(struct.pack("<B", 1))
                arr = t_cpu.numpy().astype(np.int64, copy=False)
            else:
                f.write(struct.pack("<B", 0))
                arr = t_cpu.numpy().astype(np.float32, copy=False)
            f.write(struct.pack("<I", arr.ndim))
            for d in arr.shape:
                f.write(struct.pack("<q", int(d)))
            f.write(arr.tobytes())


def save_ckpt(path: str, tensors: Dict[str, torch.Tensor]) -> None:
    """Export state_dict in InfiniTrain native Checkpoint::SaveStateDictFile (CKPT v1) binary format."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ckpt_magic = 0x54504B43  # 'CKPT'
    ckpt_version = 1
    with open(path, "wb") as f:
        f.write(struct.pack("<III", ckpt_magic, ckpt_version, len(tensors)))
        for name, t in tensors.items():
            name_b = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_b)))
            f.write(name_b)
            t_cpu = t.detach().cpu().contiguous()
            if t_cpu.dtype == torch.int64:
                dtype_code = 8  # infini_train::DataType::kINT64
                arr = t_cpu.numpy().astype(np.int64, copy=False)
            else:
                dtype_code = 11  # infini_train::DataType::kFLOAT32
                arr = t_cpu.numpy().astype(np.float32, copy=False)
            if arr.ndim == 0:
                arr = arr.reshape(1)
            f.write(struct.pack("<bI", dtype_code, arr.ndim))
            for d in arr.shape:
                f.write(struct.pack("<q", int(d)))
            raw = arr.tobytes()
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)


def save_safetensors(path: str, tensors: Dict[str, torch.Tensor]) -> None:
    """Export state_dict in standard HuggingFace .safetensors binary format."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    header_obj: Dict[str, object] = {"__metadata__": {"format": "pt"}}
    payloads: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        t_cpu = tensors[name].detach().cpu().contiguous()
        if t_cpu.dtype == torch.int64:
            st_dtype = "I64"
            arr = t_cpu.numpy().astype(np.int64, copy=False)
        else:
            st_dtype = "F32"
            arr = t_cpu.numpy().astype(np.float32, copy=False)
        raw = arr.tobytes()
        header_obj[name] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, offset + len(raw)],
        }
        payloads.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for raw in payloads:
            f.write(raw)


def read_itvt(path: str) -> Dict[str, np.ndarray]:
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"ITVT", f"Invalid magic {magic} in {path}"
        (count,) = struct.unpack("<I", f.read(4))
        out = {}
        for _ in range(count):
            (name_len,) = struct.unpack("<I", f.read(4))
            name = f.read(name_len).decode("utf-8")
            (dtype_code,) = struct.unpack("<B", f.read(1))
            (ndim,) = struct.unpack("<I", f.read(4))
            shape = struct.unpack(f"<{ndim}q", f.read(8 * ndim)) if ndim > 0 else ()
            np_dtype = np.int64 if dtype_code == 1 else np.float32
            n_elems = int(np.prod(shape)) if ndim > 0 else 1
            raw = f.read(n_elems * np.dtype(np_dtype).itemsize)
            arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape).copy()
            out[name] = arr
    return out


def compute_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64)).ravel()
    b64 = b.astype(np.float64).ravel()
    a64 = a.astype(np.float64).ravel()
    rel_l2 = float(np.linalg.norm(a64 - b64) / (np.linalg.norm(b64) + 1e-12))
    return {
        "max_abs": float(np.max(diff)) if diff.size else 0.0,
        "mean_abs": float(np.mean(diff)) if diff.size else 0.0,
        "p50": float(np.percentile(diff, 50)) if diff.size else 0.0,
        "p95": float(np.percentile(diff, 95)) if diff.size else 0.0,
        "p99": float(np.percentile(diff, 99)) if diff.size else 0.0,
        "rel_l2": rel_l2,
    }


def write_manifest(path: str, kv: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for k, v in kv.items():
            f.write(f"{k}={v}\n")


def run_infinitrain_align(
    binary: str, config_path: str, device: str, align_dir: str
) -> None:
    cmd = [
        binary,
        f"--device={device}",
        f"--config_path={config_path}",
        f"--align_dir={align_dir}",
    ]
    subprocess.check_call(cmd)


def align_operators(
    binary: str, config_path: str, device: str, tmp_root: str
) -> List[dict]:
    torch.manual_seed(1234)
    results = []
    logits_tol = 1e-4 if device == "cpu" else 1e-3
    grad_tol = 1e-4 if device == "cpu" else 1e-3

    # 1. Conv2d cases across bs in [1, 8, 128] & res in [32, 64]
    conv_specs = [
        ("conv2d_3x3_s1_p1", 8, 16, 3, 1, 1, 1, 1, 1),
        ("conv2d_3x3_winograd", 16, 32, 3, 1, 1, 1, 1, 1),
        ("conv2d_3x3_winograd_64", 64, 64, 3, 1, 1, 1, 1, 0),
        ("conv2d_3x3_s2_p1", 16, 32, 3, 2, 1, 1, 1, 0),
        ("conv2d_1x1_pw", 16, 32, 1, 1, 0, 1, 1, 1),
        ("conv2d_groups2", 8, 16, 3, 1, 1, 1, 2, 0),
        ("conv2d_depthwise", 16, 16, 3, 1, 1, 1, 16, 0),
        ("conv2d_depthwise_mult2", 8, 16, 3, 1, 1, 1, 8, 1),
        ("conv2d_dilated2", 8, 16, 3, 1, 2, 2, 1, 1),
    ]
    shapes = [(1, 32), (8, 32), (128, 32), (8, 64), (128, 64)]

    for cname, cin, cout, k, s, p, d, g, bias in conv_specs:
        for bs, hw in shapes:
            if device == "cpu" and bs == 128 and hw == 64:
                continue
            case_dir = os.path.join(tmp_root, f"{device}_{cname}_b{bs}_r{hw}")
            os.makedirs(case_dir, exist_ok=True)
            conv = nn.Conv2d(cin, cout, k, s, p, d, g, bias=bool(bias)).to(device)
            x = torch.randn(bs, cin, hw, hw, device=device, requires_grad=True)
            y = conv(x)
            gy = torch.randn_like(y)
            y.backward(gy)

            inp = {"x": x, "weight": conv.weight, "grad_y": gy}
            if bias:
                inp["bias"] = conv.bias
            save_itvt(os.path.join(case_dir, "input.bin"), inp)
            write_manifest(
                os.path.join(case_dir, "manifest.txt"),
                {
                    "mode": "op",
                    "op": "conv2d",
                    "in_ch": cin,
                    "out_ch": cout,
                    "k": k,
                    "s": s,
                    "p": p,
                    "d": d,
                    "groups": g,
                    "bias": bias,
                },
            )
            run_infinitrain_align(binary, config_path, device, case_dir)
            out = read_itvt(os.path.join(case_dir, "out.bin"))
            m_y = compute_metrics(out["y"], y.detach().cpu().numpy())
            m_dx = compute_metrics(out["dx"], x.grad.detach().cpu().numpy())
            m_dw = compute_metrics(
                out["d_weight"], conv.weight.grad.detach().cpu().numpy()
            )
            assert m_y["max_abs"] <= logits_tol, f"{cname} b{bs} r{hw} y: {m_y}"
            assert m_y["rel_l2"] <= 1e-4, f"{cname} b{bs} r{hw} y rel_l2: {m_y}"
            assert m_dx["rel_l2"] <= grad_tol, f"{cname} b{bs} r{hw} dx: {m_dx}"
            assert m_dw["rel_l2"] <= grad_tol, f"{cname} b{bs} r{hw} dw: {m_dw}"
            if bias:
                m_db = compute_metrics(
                    out["d_bias"], conv.bias.grad.detach().cpu().numpy()
                )
                assert m_db["rel_l2"] <= grad_tol, f"{cname} b{bs} r{hw} db: {m_db}"
            results.append(
                {
                    "suite": "op",
                    "name": f"{cname}_b{bs}_r{hw}",
                    "device": device,
                    "y": m_y,
                    "dx": m_dx,
                    "dw": m_dw,
                }
            )

    if device == "cuda":
        for wname, cin, cout, bias in [
            ("conv2d_winograd_amp_16_32", 16, 32, 1),
            ("conv2d_winograd_amp_64_64", 64, 64, 0),
        ]:
            for amp_dt in ["float16", "bfloat16"]:
                pt_dt = torch.float16 if amp_dt == "float16" else torch.bfloat16
                case_dir = os.path.join(tmp_root, f"{device}_{wname}_{amp_dt}")
                os.makedirs(case_dir, exist_ok=True)
                conv = nn.Conv2d(cin, cout, 3, 1, 1, 1, 1, bias=bool(bias)).to(device)
                x = torch.randn(128, cin, 32, 32, device=device, requires_grad=True)
                with torch.amp.autocast("cuda", dtype=pt_dt):
                    y = conv(x)
                gy_f32 = torch.randn(128, cout, 32, 32, device=device)
                gy = gy_f32.to(pt_dt)
                y.backward(gy)

                inp = {"x": x, "weight": conv.weight, "grad_y": gy.float()}
                if bias:
                    inp["bias"] = conv.bias
                save_itvt(os.path.join(case_dir, "input.bin"), inp)
                write_manifest(
                    os.path.join(case_dir, "manifest.txt"),
                    {
                        "mode": "op",
                        "op": "conv2d",
                        "in_ch": cin,
                        "out_ch": cout,
                        "k": 3,
                        "s": 1,
                        "p": 1,
                        "d": 1,
                        "groups": 1,
                        "bias": bias,
                        "amp_dtype": amp_dt,
                    },
                )
                run_infinitrain_align(binary, config_path, device, case_dir)
                out = read_itvt(os.path.join(case_dir, "out.bin"))
                m_y = compute_metrics(out["y"], y.detach().float().cpu().numpy())
                m_dx = compute_metrics(out["dx"], x.grad.detach().float().cpu().numpy())
                m_dw = compute_metrics(
                    out["d_weight"],
                    conv.weight.grad.detach().float().cpu().numpy(),
                )
                tol = 2e-2 if amp_dt == "float16" else 3e-2
                assert m_y["rel_l2"] <= tol, f"{wname} {amp_dt} y: {m_y}"
                assert m_dx["rel_l2"] <= tol, f"{wname} {amp_dt} dx: {m_dx}"
                assert m_dw["rel_l2"] <= tol, f"{wname} {amp_dt} dw: {m_dw}"
                if bias:
                    m_db = compute_metrics(
                        out["d_bias"],
                        conv.bias.grad.detach().float().cpu().numpy(),
                    )
                    assert m_db["rel_l2"] <= tol, f"{wname} {amp_dt} db: {m_db}"
                results.append(
                    {
                        "suite": "op_winograd_amp",
                        "name": f"{wname}_{amp_dt}",
                        "device": device,
                        "y": m_y,
                        "dx": m_dx,
                        "dw": m_dw,
                    }
                )

    # 2. BatchNorm2d train & eval across bs/res
    for training in [True, False]:
        for bs, hw in [(1, 32), (8, 32), (128, 32), (8, 64)]:
            case_dir = os.path.join(
                tmp_root, f"{device}_bn_t{int(training)}_b{bs}_r{hw}"
            )
            os.makedirs(case_dir, exist_ok=True)
            bn = nn.BatchNorm2d(16, eps=1e-5, momentum=0.1).to(device)
            with torch.no_grad():
                bn.weight.uniform_(0.5, 1.5)
                bn.bias.uniform_(-0.5, 0.5)
                bn.running_mean.uniform_(-0.3, 0.3)
                bn.running_var.uniform_(0.5, 2.0)
            bn.train(training)
            x = torch.randn(bs, 16, hw, hw, device=device, requires_grad=True)
            inp = {
                "x": x,
                "weight": bn.weight,
                "bias": bn.bias,
                "running_mean": bn.running_mean.clone(),
                "running_var": bn.running_var.clone(),
            }
            y = bn(x)
            gy = torch.randn_like(y)
            inp["grad_y"] = gy
            y.backward(gy)

            save_itvt(os.path.join(case_dir, "input.bin"), inp)
            write_manifest(
                os.path.join(case_dir, "manifest.txt"),
                {
                    "mode": "op",
                    "op": "batchnorm2d",
                    "in_ch": 16,
                    "training": int(training),
                },
            )
            run_infinitrain_align(binary, config_path, device, case_dir)
            out = read_itvt(os.path.join(case_dir, "out.bin"))
            m_y = compute_metrics(out["y"], y.detach().cpu().numpy())
            m_dx = compute_metrics(out["dx"], x.grad.detach().cpu().numpy())
            m_rm = compute_metrics(
                out["running_mean"], bn.running_mean.detach().cpu().numpy()
            )
            m_rv = compute_metrics(
                out["running_var"], bn.running_var.detach().cpu().numpy()
            )
            assert m_y["max_abs"] <= logits_tol, f"bn y: {m_y}"
            assert m_dx["rel_l2"] <= grad_tol, f"bn dx: {m_dx}"
            assert m_rm["max_abs"] <= 1e-5, f"bn rm: {m_rm}"
            assert m_rv["max_abs"] <= 1e-5, f"bn rv: {m_rv}"
            results.append(
                {
                    "suite": "op",
                    "name": f"batchnorm2d_train{int(training)}_b{bs}_r{hw}",
                    "device": device,
                    "y": m_y,
                    "dx": m_dx,
                    "running_mean": m_rm,
                    "running_var": m_rv,
                }
            )

    # 3. ReLU, ReLU6, MaxPool2d, AdaptiveAvgPool2d, Flatten, Add
    other_ops = [
        ("relu", {"op": "relu"}, (8, 16, 32, 32)),
        ("relu6", {"op": "relu6"}, (8, 16, 32, 32)),
        ("maxpool2d", {"op": "maxpool2d", "k": 3, "s": 2, "p": 1}, (8, 16, 32, 32)),
        (
            "adaptive_avgpool2d_1",
            {"op": "adaptive_avgpool2d", "output_size": 1},
            (8, 32, 8, 8),
        ),
        (
            "adaptive_avgpool2d_2",
            {"op": "adaptive_avgpool2d", "output_size": 2},
            (8, 16, 7, 7),
        ),
        ("flatten", {"op": "flatten"}, (8, 16, 4, 4)),
        ("add", {"op": "add"}, (8, 16, 32, 32)),
    ]
    for oname, manifest_extra, shape in other_ops:
        case_dir = os.path.join(tmp_root, f"{device}_{oname}")
        os.makedirs(case_dir, exist_ok=True)
        x = torch.randn(*shape, device=device, requires_grad=True)
        inp = {"x": x}
        if oname == "relu":
            y = torch.relu(x)
        elif oname == "relu6":
            y = torch.nn.functional.relu6(x)
        elif oname == "maxpool2d":
            # Perturb slightly to minimize float tie ambiguity in random noise
            y = torch.nn.functional.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        elif oname == "adaptive_avgpool2d_1":
            y = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        elif oname == "adaptive_avgpool2d_2":
            y = torch.nn.functional.adaptive_avg_pool2d(x, (2, 2))
        elif oname == "flatten":
            y = torch.flatten(x, 1, -1)
        elif oname == "add":
            x2 = torch.randn(*shape, device=device, requires_grad=True)
            inp["x2"] = x2
            y = x + x2
        gy = torch.randn_like(y)
        inp["grad_y"] = gy
        y.backward(gy)

        save_itvt(os.path.join(case_dir, "input.bin"), inp)
        manifest = {"mode": "op"}
        manifest.update(manifest_extra)
        write_manifest(os.path.join(case_dir, "manifest.txt"), manifest)
        run_infinitrain_align(binary, config_path, device, case_dir)
        out = read_itvt(os.path.join(case_dir, "out.bin"))
        m_y = compute_metrics(out["y"], y.detach().cpu().numpy())
        m_dx = compute_metrics(out["dx"], x.grad.detach().cpu().numpy())
        assert m_y["max_abs"] <= logits_tol, f"{oname} y: {m_y}"
        assert m_dx["rel_l2"] <= grad_tol, f"{oname} dx: {m_dx}"
        results.append(
            {"suite": "op", "name": oname, "device": device, "y": m_y, "dx": m_dx}
        )

    # 4. Fused BatchNorm2d + ReLU / ReLU6 (FP32, and BF16/FP16 on CUDA) & BN options
    fused_specs = [
        (1, "relu", True, True, "float32"),
        (2, "relu6", True, True, "float32"),
        (2, "relu6", False, True, "float32"),
        (0, "none_noaffine", True, False, "float32"),
    ]
    if device == "cuda":
        fused_specs.extend(
            [
                (1, "relu", True, True, "bfloat16"),
                (2, "relu6", True, True, "bfloat16"),
                (1, "relu", True, True, "float16"),
                (2, "relu6", True, True, "float16"),
            ]
        )
    for act_code, act_name, is_train, affine, amp_dt in fused_specs:
        track = affine
        case_dir = os.path.join(
            tmp_root,
            f"{device}_fused_bn_{act_name}_t{int(is_train)}_a{int(affine)}_{amp_dt}",
        )
        os.makedirs(case_dir, exist_ok=True)
        pt_dt = (
            torch.bfloat16
            if amp_dt == "bfloat16"
            else (torch.float16 if amp_dt == "float16" else torch.float32)
        )
        bn = nn.BatchNorm2d(
            16, eps=1e-5, momentum=0.1, affine=affine, track_running_stats=track
        ).to(device)
        if affine:
            with torch.no_grad():
                bn.weight.fill_(0.2)
                bn.bias.fill_(1.5)
        if track:
            with torch.no_grad():
                bn.running_mean.uniform_(-0.2, 0.2)
                bn.running_var.uniform_(0.5, 1.5)
        bn.train(is_train)
        x_f32 = torch.randn(16, 16, 16, 16, device=device)
        x = x_f32.to(pt_dt).detach().requires_grad_(True)
        inp = {"x": x_f32}
        if affine:
            inp["weight"] = bn.weight
            inp["bias"] = bn.bias
        if track:
            inp["running_mean"] = bn.running_mean.clone()
            inp["running_var"] = bn.running_var.clone()
        y_bn = bn(x)
        if act_code == 1:
            y = torch.relu(y_bn)
        elif act_code == 2:
            y = torch.nn.functional.relu6(y_bn)
        else:
            y = y_bn
        gy_f32 = torch.randn(16, 16, 16, 16, device=device)
        gy = gy_f32.to(pt_dt)
        inp["grad_y"] = gy_f32 if amp_dt == "float32" else gy.float()
        y.backward(gy)

        save_itvt(os.path.join(case_dir, "input.bin"), inp)
        manifest = {
            "mode": "op",
            "op": "fused_bn_act",
            "in_ch": 16,
            "training": int(is_train),
            "affine": int(affine),
            "track_running_stats": int(track),
            "activation": act_code,
            "amp_dtype": amp_dt,
        }
        write_manifest(os.path.join(case_dir, "manifest.txt"), manifest)
        run_infinitrain_align(binary, config_path, device, case_dir)
        out = read_itvt(os.path.join(case_dir, "out.bin"))
        m_y = compute_metrics(out["y"], y.detach().float().cpu().numpy())
        m_dx = compute_metrics(out["dx"], x.grad.detach().float().cpu().numpy())
        tol_y = 2e-2 if amp_dt != "float32" else logits_tol
        tol_dx = 3e-2 if amp_dt != "float32" else grad_tol
        assert m_y["rel_l2"] <= tol_y, f"fused_bn {act_name} {amp_dt} y: {m_y}"
        assert m_dx["rel_l2"] <= tol_dx, f"fused_bn {act_name} {amp_dt} dx: {m_dx}"
        if affine:
            m_dw = compute_metrics(
                out["d_weight"], bn.weight.grad.detach().float().cpu().numpy()
            )
            m_db = compute_metrics(
                out["d_bias"], bn.bias.grad.detach().float().cpu().numpy()
            )
            assert m_dw["rel_l2"] <= tol_dx, f"fused_bn {act_name} {amp_dt} dw: {m_dw}"
            assert m_db["rel_l2"] <= tol_dx, f"fused_bn {act_name} {amp_dt} db: {m_db}"
        results.append(
            {
                "suite": "op_fused_bn",
                "name": f"fused_bn_{act_name}_t{int(is_train)}_a{int(affine)}_{amp_dt}",
                "device": device,
                "y": m_y,
                "dx": m_dx,
            }
        )

    return results


def align_models(
    binary: str, config_path: str, device: str, tmp_root: str
) -> List[dict]:
    results = []
    logits_tol = 1e-4 if device == "cpu" else 1e-3
    grad_tol = 1e-4 if device == "cpu" else 1e-3

    for model_name in ["resnet18", "mobilenet_v2"]:
        model_shapes = [(1, 32), (8, 32), (128, 32), (8, 64)]
        if device == "cuda":
            model_shapes.append((128, 64))
        for training in [True, False]:
            for bs, hw in model_shapes:
                if not training and (bs, hw) != (8, 32):
                    continue
                torch.manual_seed(2026)
                m = build_model(model_name, config_path).to(device)
                x = torch.randn(bs, 3, hw, hw, device=device)
                target = torch.randint(0, 10, (bs,), device=device, dtype=torch.int64)
                if not training:
                    # Warm up BN stats on a separate batch and offset bias away from 0
                    # so eval strict per-tensor checks avoid discontinuous ReLU/ReLU6 kinks.
                    with torch.no_grad():
                        m.train(True)
                        m(torch.randn_like(x))
                        bshift = 2.0 if model_name == "resnet18" else 1.5
                        for mod in m.modules():
                            if isinstance(mod, nn.BatchNorm2d):
                                mod.bias.fill_(bshift)
                                mod.weight.fill_(0.1)
                m.train(training)
                do_step = training and (bs, hw) == (8, 32)

                case_dir = os.path.join(
                    tmp_root,
                    f"{device}_{model_name}_t{int(training)}_b{bs}_r{hw}",
                )
                os.makedirs(case_dir, exist_ok=True)
                save_itvt(os.path.join(case_dir, "weights.bin"), m.state_dict())
                save_itvt(
                    os.path.join(case_dir, "input.bin"), {"x": x, "target": target}
                )
                write_manifest(
                    os.path.join(case_dir, "manifest.txt"),
                    {
                        "mode": "model_step",
                        "model": model_name,
                        "training": int(training),
                        "do_step": int(do_step),
                        "lr": 0.1,
                        "momentum": 0.9,
                        "weight_decay": 5e-4,
                    },
                )

                opt = torch.optim.SGD(
                    m.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
                )
                opt.zero_grad()
                logits = m(x)
                loss = nn.functional.cross_entropy(logits, target)
                loss.backward()
                logits_np = logits.detach().cpu().numpy().copy()
                loss_val = float(loss.item())
                grads_pt = {
                    name: p.grad.detach().cpu().numpy().copy()
                    for name, p in m.named_parameters()
                }
                if do_step:
                    opt.step()
                updated_pt = (
                    {
                        name: p.detach().cpu().numpy().copy()
                        for name, p in m.named_parameters()
                    }
                    if do_step
                    else {}
                )
                bufs_pt = {
                    bname: buf.detach().cpu().numpy().copy()
                    for bname, buf in m.named_buffers()
                }
                del m, x, target, opt, logits, loss
                if device == "cuda":
                    torch.cuda.empty_cache()

                run_infinitrain_align(binary, config_path, device, case_dir)
                out = read_itvt(os.path.join(case_dir, "out.bin"))

                m_logits = compute_metrics(out["logits"], logits_np)
                m_loss = compute_metrics(
                    out["loss"], np.array([loss_val], dtype=np.float32)
                )

                max_grad_rel_l2 = 0.0
                worst_grad_name = ""
                all_pt_grads = []
                all_it_grads = []
                for name, g_pt in grads_pt.items():
                    g_it = out[f"grad.{name}"]
                    gm = compute_metrics(g_it, g_pt)
                    all_pt_grads.append(g_pt.ravel())
                    all_it_grads.append(g_it.ravel())
                    if gm["rel_l2"] > max_grad_rel_l2:
                        max_grad_rel_l2 = gm["rel_l2"]
                        worst_grad_name = name

                m_global_grad = compute_metrics(
                    np.concatenate(all_it_grads), np.concatenate(all_pt_grads)
                )

                assert (
                    m_logits["max_abs"] <= logits_tol
                ), f"{model_name} {device} b{bs} r{hw} logits: {m_logits}"
                assert (
                    m_logits["rel_l2"] <= 1e-4
                ), f"{model_name} {device} b{bs} r{hw} logits rel_l2: {m_logits}"
                assert m_loss["max_abs"] <= 1e-5, f"{model_name} loss: {m_loss}"

                if not training:
                    assert (
                        max_grad_rel_l2 <= grad_tol
                    ), f"{model_name} {device} eval worst grad {worst_grad_name}={max_grad_rel_l2}"
                else:
                    assert (
                        m_global_grad["rel_l2"] <= 2.5e-2
                    ), f"{model_name} {device} train global_grad_rel_l2={m_global_grad['rel_l2']}"

                max_upd_abs = 0.0
                max_buf_abs = 0.0
                for bname, buf_np in bufs_pt.items():
                    if "num_batches_tracked" in bname:
                        assert int(out[f"buf.{bname}"].item()) == int(buf_np.item())
                        continue
                    bm = compute_metrics(out[f"buf.{bname}"], buf_np)
                    max_buf_abs = max(max_buf_abs, bm["max_abs"])
                assert (
                    max_buf_abs <= 1e-5
                ), f"{model_name} BN buffer max_abs={max_buf_abs}"

                if do_step:
                    for name, p_np in updated_pt.items():
                        um = compute_metrics(out[f"updated.{name}"], p_np)
                        max_upd_abs = max(max_upd_abs, um["max_abs"])
                    # With lr=0.1 and bn.bias=0, ReLU/ReLU6 zero-crossing flips scale updated param diff by lr
                    upd_tol = 1e-5 if not training else 1e-2
                    assert (
                        max_upd_abs <= upd_tol
                    ), f"{model_name} updated param max_abs={max_upd_abs}"

                results.append(
                    {
                        "suite": "model",
                        "name": f"{model_name}_train{int(training)}_b{bs}_r{hw}",
                        "device": device,
                        "logits": m_logits,
                        "loss_abs": m_loss["max_abs"],
                        "global_grad": m_global_grad,
                        "max_grad_rel_l2": max_grad_rel_l2,
                        "worst_grad_name": worst_grad_name,
                        "max_updated_param_abs": max_upd_abs if do_step else None,
                        "max_bn_buf_abs": max_buf_abs,
                    }
                )

        # Strict kink-free SGD step + parameter update check (eval mode with do_step=1):
        torch.manual_seed(2026)
        m_ev = build_model(model_name, config_path).to(device)
        x_ev = torch.randn(8, 3, 32, 32, device=device)
        t_ev = torch.randint(0, 10, (8,), device=device, dtype=torch.int64)
        with torch.no_grad():
            m_ev.train(True)
            m_ev(torch.randn_like(x_ev))
            bshift = 2.0 if model_name == "resnet18" else 1.5
            for mod in m_ev.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.bias.fill_(bshift)
                    mod.weight.fill_(0.1)
        m_ev.train(False)
        ev_dir = os.path.join(tmp_root, f"{device}_{model_name}_eval_step")
        os.makedirs(ev_dir, exist_ok=True)
        save_itvt(os.path.join(ev_dir, "weights.bin"), m_ev.state_dict())
        save_itvt(os.path.join(ev_dir, "input.bin"), {"x": x_ev, "target": t_ev})
        write_manifest(
            os.path.join(ev_dir, "manifest.txt"),
            {
                "mode": "model_step",
                "model": model_name,
                "training": 0,
                "do_step": 1,
                "lr": 0.1,
                "momentum": 0.9,
                "weight_decay": 5e-4,
            },
        )
        opt_ev = torch.optim.SGD(
            m_ev.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
        )
        opt_ev.zero_grad()
        nn.functional.cross_entropy(m_ev(x_ev), t_ev).backward()
        opt_ev.step()
        run_infinitrain_align(binary, config_path, device, ev_dir)
        out_ev = read_itvt(os.path.join(ev_dir, "out.bin"))
        ev_max_upd = max(
            compute_metrics(out_ev[f"updated.{n}"], p.detach().cpu().numpy())["max_abs"]
            for n, p in m_ev.named_parameters()
        )
        assert (
            ev_max_upd <= 1e-5
        ), f"{model_name} {device} eval SGD updated param max_abs={ev_max_upd}"
        results.append(
            {
                "suite": "eval_sgd_step",
                "name": f"{model_name}_eval_sgd_step",
                "device": device,
                "max_updated_param_abs": ev_max_upd,
            }
        )

        # Strict kink-free TRAIN mode full-model forward + backward + BN EMA + SGD step
        # loaded from InfiniTrain native CKPT binary format (Checkpoint::LoadStateDictFile):
        torch.manual_seed(2027)
        m_tr = build_model(model_name, config_path).to(device)
        x_tr = torch.randn(8, 3, 32, 32, device=device)
        t_tr = torch.randint(0, 10, (8,), device=device, dtype=torch.int64)
        with torch.no_grad():
            bshift = 2.0 if model_name == "resnet18" else 1.5
            for mod in m_tr.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.bias.fill_(bshift)
                    mod.weight.fill_(0.1)
        m_tr.train(True)
        tr_dir = os.path.join(tmp_root, f"{device}_{model_name}_train_ckpt_step")
        os.makedirs(tr_dir, exist_ok=True)
        save_ckpt(os.path.join(tr_dir, "weights.ckpt"), m_tr.state_dict())
        save_itvt(os.path.join(tr_dir, "input.bin"), {"x": x_tr, "target": t_tr})
        write_manifest(
            os.path.join(tr_dir, "manifest.txt"),
            {
                "mode": "model_step",
                "model": model_name,
                "training": 1,
                "do_step": 1,
                "lr": 0.1,
                "momentum": 0.9,
                "weight_decay": 5e-4,
            },
        )
        opt_tr = torch.optim.SGD(
            m_tr.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
        )
        opt_tr.zero_grad()
        tr_logits = m_tr(x_tr)
        tr_loss = nn.functional.cross_entropy(tr_logits, t_tr)
        tr_loss.backward()
        tr_grads_pt = {
            n: p.grad.detach().cpu().numpy().copy() for n, p in m_tr.named_parameters()
        }
        opt_tr.step()
        run_infinitrain_align(binary, config_path, device, tr_dir)
        out_tr = read_itvt(os.path.join(tr_dir, "out.bin"))
        tr_m_logits = compute_metrics(
            out_tr["logits"], tr_logits.detach().cpu().numpy()
        )
        tr_m_loss = compute_metrics(
            out_tr["loss"], np.array([float(tr_loss.item())], dtype=np.float32)
        )
        tr_m_global_grad = compute_metrics(
            np.concatenate([out_tr[f"grad.{n}"].ravel() for n in tr_grads_pt]),
            np.concatenate([g_pt.ravel() for g_pt in tr_grads_pt.values()]),
        )
        tr_max_nontrivial_grad_rel = 0.0
        for n, g_pt in tr_grads_pt.items():
            gm = compute_metrics(out_tr[f"grad.{n}"], g_pt)
            # BN bias preceding 1x1-Conv + BN(train=True) has analytically zero gradient (~1e-10 noise)
            assert (
                gm["rel_l2"] <= grad_tol or gm["max_abs"] <= 1e-6
            ), f"{model_name} {device} train_ckpt grad {n}: {gm}"
            if np.linalg.norm(g_pt) >= 1e-4:
                tr_max_nontrivial_grad_rel = max(
                    tr_max_nontrivial_grad_rel, gm["rel_l2"]
                )
        tr_max_upd = max(
            compute_metrics(out_tr[f"updated.{n}"], p.detach().cpu().numpy())["max_abs"]
            for n, p in m_tr.named_parameters()
        )
        tr_max_buf = max(
            compute_metrics(out_tr[f"buf.{bn}"], b.detach().cpu().numpy())["max_abs"]
            for bn, b in m_tr.named_buffers()
            if "num_batches_tracked" not in bn
        )
        assert tr_m_logits["max_abs"] <= logits_tol, f"train_ckpt logits: {tr_m_logits}"
        assert tr_m_logits["rel_l2"] <= 1e-4, f"train_ckpt logits rel: {tr_m_logits}"
        assert tr_m_loss["max_abs"] <= 1e-5, f"train_ckpt loss: {tr_m_loss}"
        assert (
            tr_m_global_grad["rel_l2"] <= grad_tol
        ), f"{model_name} {device} train_ckpt global_grad={tr_m_global_grad}"
        assert (
            tr_max_upd <= 1e-5
        ), f"{model_name} {device} train_ckpt SGD updated param max_abs={tr_max_upd}"
        assert (
            tr_max_buf <= 1e-5
        ), f"{model_name} {device} train_ckpt BN buffer max_abs={tr_max_buf}"
        results.append(
            {
                "suite": "train_ckpt_sgd_step",
                "name": f"{model_name}_train_ckpt_sgd_step",
                "device": device,
                "logits": tr_m_logits,
                "loss_abs": tr_m_loss["max_abs"],
                "global_grad": tr_m_global_grad,
                "max_nontrivial_grad_rel_l2": tr_max_nontrivial_grad_rel,
                "max_updated_param_abs": tr_max_upd,
                "max_bn_buf_abs": tr_max_buf,
            }
        )

        # Native .safetensors full-model import + train SGD step verification
        # (+ CUDA BF16 & FP16+GradScaler mixed-precision Tensor Core alignment):
        st_modes = [("float32", torch.float32, 1.0)]
        if device == "cuda":
            st_modes.extend(
                [
                    ("bfloat16", torch.bfloat16, 1.0),
                    ("float16", torch.float16, 1024.0),
                ]
            )
        for amp_name, pt_amp_dtype, gscale in st_modes:
            torch.manual_seed(2028)
            m_st = build_model(model_name, config_path).to(device)
            x_st = torch.randn(16, 3, 32, 32, device=device)
            t_st = torch.randint(0, 10, (16,), device=device, dtype=torch.int64)
            with torch.no_grad():
                bshift = 2.0 if model_name == "resnet18" else 1.5
                for mod in m_st.modules():
                    if isinstance(mod, nn.BatchNorm2d):
                        mod.bias.fill_(bshift)
                        mod.weight.fill_(0.1)
            m_st.train(True)
            st_dir = os.path.join(
                tmp_root, f"{device}_{model_name}_safetensors_{amp_name}"
            )
            os.makedirs(st_dir, exist_ok=True)
            save_safetensors(
                os.path.join(st_dir, "weights.safetensors"), m_st.state_dict()
            )
            save_itvt(os.path.join(st_dir, "input.bin"), {"x": x_st, "target": t_st})
            write_manifest(
                os.path.join(st_dir, "manifest.txt"),
                {
                    "mode": "model_step",
                    "model": model_name,
                    "training": 1,
                    "do_step": 1,
                    "lr": 0.1,
                    "momentum": 0.9,
                    "weight_decay": 5e-4,
                    "amp_dtype": amp_name,
                    "grad_scale": gscale,
                },
            )
            opt_st = torch.optim.SGD(
                m_st.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
            )
            opt_st.zero_grad()
            if amp_name != "float32":
                with torch.amp.autocast("cuda", dtype=pt_amp_dtype):
                    st_logits = m_st(x_st)
                    st_loss = nn.functional.cross_entropy(st_logits, t_st)
            else:
                st_logits = m_st(x_st)
                st_loss = nn.functional.cross_entropy(st_logits, t_st)
            (st_loss * gscale).backward()
            if gscale > 1.0:
                for p in m_st.parameters():
                    if p.grad is not None:
                        p.grad.mul_(1.0 / gscale)
            st_grads_pt = {
                n: p.grad.detach().float().cpu().numpy().copy()
                for n, p in m_st.named_parameters()
            }
            opt_st.step()
            run_infinitrain_align(binary, config_path, device, st_dir)
            out_st = read_itvt(os.path.join(st_dir, "out.bin"))
            st_m_logits = compute_metrics(
                out_st["logits"], st_logits.detach().float().cpu().numpy()
            )
            st_m_loss = compute_metrics(
                out_st["loss"], np.array([float(st_loss.item())], dtype=np.float32)
            )
            st_m_global_grad = compute_metrics(
                np.concatenate([out_st[f"grad.{n}"].ravel() for n in st_grads_pt]),
                np.concatenate([g_pt.ravel() for g_pt in st_grads_pt.values()]),
            )
            st_max_upd = max(
                compute_metrics(out_st[f"updated.{n}"], p.detach().cpu().numpy())[
                    "max_abs"
                ]
                for n, p in m_st.named_parameters()
            )
            if amp_name == "float32":
                assert st_m_logits["max_abs"] <= logits_tol, f"st logits: {st_m_logits}"
                assert (
                    st_m_global_grad["rel_l2"] <= grad_tol
                ), f"st grad: {st_m_global_grad}"
                assert st_max_upd <= 1e-5, f"st upd: {st_max_upd}"
            elif amp_name == "float16":
                assert (
                    st_m_logits["rel_l2"] <= 5e-3
                ), f"{model_name} fp16 logits: {st_m_logits}"
                assert (
                    st_m_global_grad["rel_l2"] <= 1.5e-2
                ), f"{model_name} fp16 grad: {st_m_global_grad}"
                assert st_max_upd <= 2e-3, f"{model_name} fp16 upd: {st_max_upd}"
            else:
                assert (
                    st_m_logits["rel_l2"] <= 3.5e-2
                ), f"{model_name} bf16 logits: {st_m_logits}"
                assert (
                    st_m_global_grad["rel_l2"] <= 5e-2
                ), f"{model_name} bf16 grad: {st_m_global_grad}"
                assert st_max_upd <= 1.5e-2, f"{model_name} bf16 upd: {st_max_upd}"
            results.append(
                {
                    "suite": f"safetensors_{amp_name}",
                    "name": f"{model_name}_safetensors_{amp_name}",
                    "device": device,
                    "logits": st_m_logits,
                    "loss_abs": st_m_loss["max_abs"],
                    "global_grad": st_m_global_grad,
                    "max_updated_param_abs": st_max_upd,
                }
            )

        # 10-step identical mini-batch training trajectory alignment (real CIFAR-10 if available)
        torch.manual_seed(777)
        m_multi = build_model(model_name, config_path).to(device)
        m_multi.train(True)
        case_dir = os.path.join(tmp_root, f"{device}_{model_name}_multistep")
        os.makedirs(case_dir, exist_ok=True)
        save_itvt(os.path.join(case_dir, "weights.bin"), m_multi.state_dict())
        multi_lr = 0.0005
        opt = torch.optim.SGD(
            m_multi.parameters(), lr=multi_lr, momentum=0.9, weight_decay=5e-4
        )
        num_steps = 10
        multi_bs = 128
        cifar_bin = os.path.join(
            os.path.dirname(os.path.abspath(config_path)),
            "..",
            "..",
            "data",
            "cifar10",
            "cifar-10-batches-bin",
            "data_batch_1.bin",
        )
        cifar_imgs = None
        cifar_lbls = None
        if os.path.exists(cifar_bin):
            need = num_steps * multi_bs
            with open(cifar_bin, "rb") as bf:
                raw = bf.read(need * 3073)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(need, 3073)
            cifar_lbls = torch.from_numpy(arr[:, 0].astype(np.int64))
            imgs_f = arr[:, 1:].reshape(need, 3, 32, 32).astype(np.float32) / 255.0
            mean_v = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(
                1, 3, 1, 1
            )
            std_v = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(
                1, 3, 1, 1
            )
            cifar_imgs = torch.from_numpy((imgs_f - mean_v) / std_v)

        inp_map = {}
        pt_losses = []
        for s in range(num_steps):
            if cifar_imgs is not None:
                xs = cifar_imgs[s * multi_bs : (s + 1) * multi_bs].to(device)
                ts = cifar_lbls[s * multi_bs : (s + 1) * multi_bs].to(device)
            else:
                xs = torch.randn(multi_bs, 3, 32, 32, device=device)
                ts = torch.randint(0, 10, (multi_bs,), device=device, dtype=torch.int64)
            inp_map[f"x_{s}"] = xs
            inp_map[f"t_{s}"] = ts
            opt.zero_grad()
            loss = nn.functional.cross_entropy(m_multi(xs), ts)
            pt_losses.append(float(loss.item()))
            loss.backward()
            opt.step()

        save_itvt(os.path.join(case_dir, "input.bin"), inp_map)
        write_manifest(
            os.path.join(case_dir, "manifest.txt"),
            {
                "mode": "multi_step",
                "model": model_name,
                "num_steps": num_steps,
                "lr": multi_lr,
                "momentum": 0.9,
                "weight_decay": 5e-4,
            },
        )
        run_infinitrain_align(binary, config_path, device, case_dir)
        out = read_itvt(os.path.join(case_dir, "out.bin"))
        max_loss_rel = 0.0
        it_losses = []
        for s in range(num_steps):
            it_l = float(out[f"loss_{s}"].item())
            it_losses.append(it_l)
            rel = abs(it_l - pt_losses[s]) / (abs(pt_losses[s]) + 1e-12)
            max_loss_rel = max(max_loss_rel, rel)
        assert max_loss_rel <= 2e-2, f"{model_name} 10-step rel={max_loss_rel}"
        results.append(
            {
                "suite": "multi_step",
                "name": f"{model_name}_10step_lr{multi_lr}_b{multi_bs}",
                "device": device,
                "max_loss_rel": max_loss_rel,
                "pt_losses": pt_losses,
                "it_losses": it_losses,
            }
        )

        # Checkpoint save/reload continuity check on model
        ckpt_dir = os.path.join(tmp_root, f"{device}_{model_name}_ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)
        m_ckpt = build_model(model_name, config_path).to(device)
        save_itvt(os.path.join(ckpt_dir, "weights.bin"), m_ckpt.state_dict())
        save_itvt(
            os.path.join(ckpt_dir, "input.bin"),
            {
                "x_0": inp_map["x_0"],
                "t_0": inp_map["t_0"],
                "x_1": inp_map["x_1"],
                "t_1": inp_map["t_1"],
            },
        )
        write_manifest(
            os.path.join(ckpt_dir, "manifest.txt"),
            {
                "mode": "ckpt_resume",
                "model": model_name,
                "lr": 0.1,
                "momentum": 0.9,
                "weight_decay": 5e-4,
            },
        )
        run_infinitrain_align(binary, config_path, device, ckpt_dir)
        out_ckpt = read_itvt(os.path.join(ckpt_dir, "out.bin"))
        loss_diff = abs(
            float(out_ckpt["res_loss_1"].item()) - float(out_ckpt["cont_loss_1"].item())
        )
        max_state_diff = 0.0
        for k in m_ckpt.state_dict().keys():
            diff = np.max(
                np.abs(
                    out_ckpt[f"res.{k}"].astype(np.float64)
                    - out_ckpt[f"cont.{k}"].astype(np.float64)
                )
            )
            max_state_diff = max(max_state_diff, float(diff))
        assert loss_diff == 0.0 or loss_diff <= 1e-7, f"ckpt loss_diff={loss_diff}"
        assert max_state_diff <= 1e-7, f"ckpt state_diff={max_state_diff}"
        results.append(
            {
                "suite": "ckpt_resume",
                "name": f"{model_name}_ckpt_resume",
                "device": device,
                "step2_loss_diff": loss_diff,
                "max_state_diff": max_state_diff,
            }
        )

        # ImageNet stem (7x7 Conv2d s=2 + MaxPool2d 3x3 s=2) verification at 64x64
        torch.manual_seed(2029)
        m_im = build_model(model_name, config_path, cifar_stem_override=0).to(device)
        x_im = torch.randn(4, 3, 64, 64, device=device)
        t_im = torch.randint(0, 10, (4,), device=device, dtype=torch.int64)
        with torch.no_grad():
            bshift = 2.0 if model_name == "resnet18" else 1.5
            for mod in m_im.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.bias.fill_(bshift)
                    mod.weight.fill_(0.1)
        m_im.train(True)
        im_dir = os.path.join(tmp_root, f"{device}_{model_name}_imagenet_stem")
        os.makedirs(im_dir, exist_ok=True)
        save_safetensors(os.path.join(im_dir, "weights.safetensors"), m_im.state_dict())
        save_itvt(os.path.join(im_dir, "input.bin"), {"x": x_im, "target": t_im})
        write_manifest(
            os.path.join(im_dir, "manifest.txt"),
            {
                "mode": "model_step",
                "model": model_name,
                "cifar_stem": 0,
                "training": 1,
                "do_step": 1,
                "lr": 0.1,
                "momentum": 0.9,
                "weight_decay": 5e-4,
            },
        )
        opt_im = torch.optim.SGD(
            m_im.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
        )
        opt_im.zero_grad()
        im_logits = m_im(x_im)
        im_loss = nn.functional.cross_entropy(im_logits, t_im)
        im_loss.backward()
        im_grads_pt = {
            n: p.grad.detach().cpu().numpy().copy() for n, p in m_im.named_parameters()
        }
        opt_im.step()
        run_infinitrain_align(binary, config_path, device, im_dir)
        out_im = read_itvt(os.path.join(im_dir, "out.bin"))
        im_m_logits = compute_metrics(
            out_im["logits"], im_logits.detach().cpu().numpy()
        )
        im_m_global_grad = compute_metrics(
            np.concatenate([out_im[f"grad.{n}"].ravel() for n in im_grads_pt]),
            np.concatenate([g_pt.ravel() for g_pt in im_grads_pt.values()]),
        )
        im_max_upd = max(
            compute_metrics(out_im[f"updated.{n}"], p.detach().cpu().numpy())["max_abs"]
            for n, p in m_im.named_parameters()
        )
        assert (
            im_m_logits["max_abs"] <= logits_tol
        ), f"imagenet stem logits: {im_m_logits}"
        assert (
            im_m_global_grad["rel_l2"] <= grad_tol
        ), f"imagenet stem grad: {im_m_global_grad}"
        assert im_max_upd <= 1e-5, f"imagenet stem upd: {im_max_upd}"
        results.append(
            {
                "suite": "imagenet_stem",
                "name": f"{model_name}_imagenet_stem_64",
                "device": device,
                "logits": im_m_logits,
                "global_grad": im_m_global_grad,
                "max_updated_param_abs": im_max_upd,
            }
        )

    return results


def _identity_collate(batch):
    return batch


class CIFAR10BatchDataset(torch.utils.data.Dataset):
    """Vectorized CIFAR-10 dataset compatible with DataLoader __getitems__."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        augment: bool,
        mean: np.ndarray,
        std: np.ndarray,
        seed: int = 42,
    ) -> None:
        self.images = images
        self.labels = labels
        self.augment = augment
        self.mean = mean
        self.std = std
        self.seed = seed
        self._rng = None
        self._row_offsets = np.arange(32)[None, :, None]
        self._col_offsets = np.arange(32)[None, None, :]

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            if info is not None:
                self._rng = np.random.default_rng(int(info.seed) & 0xFFFFFFFF)
            else:
                self._rng = np.random.default_rng(self.seed)
        return self._rng

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def _build_batch(self, indices: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = np.asarray(indices, dtype=np.int64)
        bs = idx.shape[0]
        batch_u8 = self.images[idx].astype(np.float32) / 255.0
        if self.augment:
            rng = self._get_rng()
            padded = np.pad(batch_u8, ((0, 0), (0, 0), (4, 4), (4, 4)), mode="constant")
            tops = rng.integers(0, 9, size=bs)[:, None, None]
            lefts = rng.integers(0, 9, size=bs)[:, None, None]
            flips = rng.random(size=bs) < 0.5
            h_idx = tops + self._row_offsets
            w_idx = lefts + self._col_offsets
            batch_arange = np.arange(bs)[:, None, None]
            aug = np.transpose(
                padded[batch_arange, :, h_idx, w_idx], (0, 3, 1, 2)
            ).copy()
            if flips.any():
                aug[flips] = aug[flips, :, :, ::-1]
            batch_f = (aug - self.mean) / self.std
        else:
            batch_f = (batch_u8 - self.mean) / self.std
        return (
            torch.from_numpy(np.ascontiguousarray(batch_f)),
            torch.from_numpy(self.labels[idx].copy()),
        )

    def __getitems__(self, indices: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._build_batch(indices)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._build_batch([index])


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)


def _run_single_pt_bench(
    model_name: str,
    config_path: str,
    device: str,
    bs: int,
    dt_name: str,
    steps: int,
    image_size: int,
    cifar_stem_override: int,
    cudnn_benchmark: bool,
) -> Tuple[float, float, float]:
    prev_cudnn_bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark and device == "cuda")
    try:
        m = build_model(model_name, config_path, cifar_stem_override).to(device)
        m.train(True)
        opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        scaler = torch.amp.GradScaler(
            "cuda", enabled=(device == "cuda" and dt_name == "float16")
        )
        pt_amp = torch.bfloat16 if dt_name == "bfloat16" else torch.float16
        x = torch.randn(bs, 3, image_size, image_size, device=device)
        t = torch.randint(0, 10, (bs,), device=device, dtype=torch.int64)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = 0.0
        for s in range(3 + steps):
            if s == 3:
                if device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            if dt_name != "float32":
                with torch.amp.autocast("cuda", dtype=pt_amp):
                    loss = nn.functional.cross_entropy(m(x), t)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss = nn.functional.cross_entropy(m(x), t)
                loss.backward()
                opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        peak_mb = (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            if device == "cuda"
            else 0.0
        )
        del m, opt, x, t
        if device == "cuda":
            torch.cuda.empty_cache()
        return (secs * 1000.0) / steps, (steps * bs) / secs, peak_mb
    finally:
        torch.backends.cudnn.benchmark = prev_cudnn_bench


def benchmark_pytorch(
    config_path: str,
    device: str,
    steps: int = 20,
    image_size: int = 32,
    cifar_stem_override: int = -1,
    batch_sizes: List[int] = None,
    cudnn_benchmark: bool = False,
    compare_cudnn_benchmark: bool = False,
) -> List[dict]:
    if batch_sizes is None:
        batch_sizes = [32, 64, 128, 256]
    rows = []
    for model_name in ["resnet18", "mobilenet_v2"]:
        dtypes = ["float32", "bfloat16", "float16"] if device == "cuda" else ["float32"]
        bench_configs = [(bs, dt) for dt in dtypes for bs in batch_sizes]
        for bs, dt_name in bench_configs:
            base_bench = False if compare_cudnn_benchmark else cudnn_benchmark
            avg_ms, ips, peak_mb = _run_single_pt_bench(
                model_name,
                config_path,
                device,
                bs,
                dt_name,
                steps,
                image_size,
                cifar_stem_override,
                base_bench,
            )
            row = {
                "model": model_name,
                "dtype": dt_name,
                "batch_size": bs,
                "image_size": image_size,
                "cudnn_benchmark": base_bench,
                "avg_step_ms": avg_ms,
                "imgs_per_sec": ips,
                "peak_mem_mb": peak_mb,
            }
            if compare_cudnn_benchmark and device == "cuda":
                at_ms, at_ips, at_peak_mb = _run_single_pt_bench(
                    model_name,
                    config_path,
                    device,
                    bs,
                    dt_name,
                    steps,
                    image_size,
                    cifar_stem_override,
                    True,
                )
                row["cudnn_autotune_step_ms"] = at_ms
                row["cudnn_autotune_imgs_per_sec"] = at_ips
                row["cudnn_autotune_peak_mem_mb"] = at_peak_mb
            rows.append(row)
    return rows


def load_cifar10_arrays(
    data_dir: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bin_dir = (
        data_dir
        if os.path.exists(os.path.join(data_dir, "data_batch_1.bin"))
        else os.path.join(data_dir, "cifar-10-batches-bin")
    )
    train_imgs = []
    train_lbls = []
    for i in range(1, 6):
        with open(os.path.join(bin_dir, f"data_batch_{i}.bin"), "rb") as f:
            arr = np.frombuffer(f.read(), dtype=np.uint8).reshape(10000, 3073)
        train_lbls.append(arr[:, 0].astype(np.int64))
        train_imgs.append(arr[:, 1:].reshape(10000, 3, 32, 32))
    with open(os.path.join(bin_dir, "test_batch.bin"), "rb") as f:
        tarr = np.frombuffer(f.read(), dtype=np.uint8).reshape(10000, 3073)
    return (
        np.concatenate(train_imgs, axis=0),
        np.concatenate(train_lbls, axis=0),
        tarr[:, 1:].reshape(10000, 3, 32, 32),
        tarr[:, 0].astype(np.int64),
    )


def train_pytorch_cifar10(
    model_name: str,
    config_path: str,
    data_dir: str,
    device: str,
    dtype_name: str,
    epochs: int,
    batch_size: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    augment: bool,
    seed: int,
    num_workers: int = 4,
    cudnn_benchmark: bool = False,
) -> dict:
    prev_cudnn_bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark and device == "cuda")
    try:
        torch.manual_seed(seed)
        np.random.seed(seed)

        train_imgs, train_lbls, test_imgs, test_lbls = load_cifar10_arrays(data_dir)
        mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(1, 3, 1, 1)

        model = build_model(model_name, config_path).to(device)
        opt = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        use_amp = device == "cuda" and dtype_name != "float32"
        pt_amp = torch.bfloat16 if dtype_name == "bfloat16" else torch.float16
        scaler = torch.amp.GradScaler(
            "cuda", enabled=(device == "cuda" and dtype_name == "float16")
        )

        train_ds = CIFAR10BatchDataset(
            train_imgs, train_lbls, augment=augment, mean=mean, std=std, seed=seed
        )
        eff_workers = max(0, int(num_workers))
        dl_gen = torch.Generator()
        dl_gen.manual_seed(seed)
        loader = None
        if eff_workers > 0:
            try:
                loader = torch.utils.data.DataLoader(
                    train_ds,
                    batch_size=batch_size,
                    shuffle=True,
                    generator=dl_gen,
                    drop_last=True,
                    num_workers=eff_workers,
                    pin_memory=(device == "cuda"),
                    persistent_workers=True,
                    worker_init_fn=_seed_worker,
                    collate_fn=_identity_collate,
                )
                probe_it = iter(loader)
                del probe_it
            except (RuntimeError, OSError) as exc:
                print(
                    f"[PyTorch] DataLoader num_workers={eff_workers} failed ({exc}); "
                    "falling back to num_workers=0",
                    flush=True,
                )
                eff_workers = 0
                loader = None

        if loader is None:
            dl_gen = torch.Generator()
            dl_gen.manual_seed(seed)
            loader = torch.utils.data.DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=True,
                generator=dl_gen,
                drop_last=True,
                num_workers=0,
                pin_memory=(device == "cuda"),
                collate_fn=_identity_collate,
            )

        test_x_all = torch.from_numpy(
            (test_imgs.astype(np.float32) / 255.0 - mean) / std
        )
        test_y_all = torch.from_numpy(test_lbls)

        history = []
        t_all0 = time.perf_counter()
        for epoch in range(epochs):
            model.train(True)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t_ep0 = time.perf_counter()
            loss_acc = (
                torch.zeros((), dtype=torch.float32, device=device)
                if device == "cuda"
                else None
            )
            loss_sum = 0.0
            samples = 0

            for xb_cpu, yb_cpu in loader:
                xb = xb_cpu.to(device, non_blocking=(device == "cuda"))
                yb = yb_cpu.to(device, non_blocking=(device == "cuda"))
                bs_cur = int(xb.shape[0])

                opt.zero_grad(set_to_none=True)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=pt_amp):
                        loss = nn.functional.cross_entropy(model(xb), yb)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss = nn.functional.cross_entropy(model(xb), yb)
                    loss.backward()
                    opt.step()

                if loss_acc is not None:
                    loss_acc += loss.detach().float() * bs_cur
                else:
                    loss_sum += float(loss.item()) * bs_cur
                samples += bs_cur

            scheduler.step()
            if device == "cuda":
                torch.cuda.synchronize()
                loss_sum = float(loss_acc.item())
            ep_secs = time.perf_counter() - t_ep0
            peak_mb = (
                torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                if device == "cuda"
                else 0.0
            )

            model.eval()
            if device == "cuda":
                test_loss_acc = torch.zeros((), dtype=torch.float64, device=device)
                correct_acc = torch.zeros((), dtype=torch.int64, device=device)
            else:
                test_loss_sum = 0.0
                correct = 0
            with torch.no_grad():
                for off in range(0, test_x_all.shape[0], batch_size):
                    xt = test_x_all[off : off + batch_size].to(
                        device, non_blocking=(device == "cuda")
                    )
                    yt = test_y_all[off : off + batch_size].to(
                        device, non_blocking=(device == "cuda")
                    )
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=pt_amp):
                            logits = model(xt)
                            tloss = nn.functional.cross_entropy(logits, yt)
                    else:
                        logits = model(xt)
                        tloss = nn.functional.cross_entropy(logits, yt)
                    if device == "cuda":
                        test_loss_acc += tloss.detach().double() * int(xt.shape[0])
                        correct_acc += (logits.argmax(dim=1) == yt).sum()
                    else:
                        test_loss_sum += float(tloss.item()) * int(xt.shape[0])
                        correct += int((logits.argmax(dim=1) == yt).sum().item())
            if device == "cuda":
                test_loss_sum = float(test_loss_acc.item())
                correct = int(correct_acc.item())

            row = {
                "epoch": epoch + 1,
                "lr": float(scheduler.get_last_lr()[0]),
                "train_loss": loss_sum / max(samples, 1),
                "test_loss": test_loss_sum / test_x_all.shape[0],
                "test_acc": 100.0 * correct / test_x_all.shape[0],
                "epoch_time_s": ep_secs,
                "imgs_per_sec": samples / max(ep_secs, 1e-6),
                "peak_mem_mb": peak_mb,
            }
            history.append(row)
            print(
                f"[PyTorch Epoch {row['epoch']:2d}/{epochs}] lr={row['lr']:.5f} | "
                f"train_loss={row['train_loss']:.4f} | test_loss={row['test_loss']:.4f} | "
                f"test_acc={row['test_acc']:.2f}% | throughput={row['imgs_per_sec']:.1f} imgs/s",
                flush=True,
            )
        total_time_s = time.perf_counter() - t_all0
        return {
            "model": model_name,
            "dtype": dtype_name,
            "seed": seed,
            "epochs": epochs,
            "num_workers": eff_workers,
            "cudnn_benchmark": bool(cudnn_benchmark and device == "cuda"),
            "total_time_s": total_time_s,
            "final_test_acc": history[-1]["test_acc"] if history else 0.0,
            "best_test_acc": max((r["test_acc"] for r in history), default=0.0),
            "peak_mem_mb": max((r["peak_mem_mb"] for r in history), default=0.0),
            "history": history,
            "final": history[-1] if history else {},
        }
    finally:
        torch.backends.cudnn.benchmark = prev_cudnn_bench


def main() -> None:
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..")
    )
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=os.path.join(repo_root, "example", "cifar10", "model_config.json"),
    )
    parser.add_argument(
        "--model", default="resnet18", choices=["resnet18", "mobilenet_v2"]
    )
    parser.add_argument(
        "--export_weights",
        default="",
        help="Export weights path (.safetensors, .ckpt, or .bin)",
    )
    parser.add_argument(
        "--export_format",
        default="auto",
        choices=["auto", "safetensors", "ckpt", "itvt"],
        help="Binary weight format when --export_weights is specified",
    )
    parser.add_argument(
        "--cpu_bin", default=os.path.join(repo_root, "build", "cpu", "cifar10")
    )
    parser.add_argument(
        "--cuda_bin", default=os.path.join(repo_root, "build", "cuda", "cifar10")
    )
    parser.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    parser.add_argument("--align", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--train_pytorch", action="store_true")
    parser.add_argument(
        "--data_dir", default=os.path.join(repo_root, "data", "cifar10")
    )
    parser.add_argument(
        "--dtype", default="float32", choices=["float32", "bfloat16", "float16"]
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_augment", action="store_true")
    parser.add_argument("--bench_steps", type=int, default=20)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--cifar_stem", type=int, default=-1)
    parser.add_argument("--bench_batch_sizes", nargs="+", type=int, default=None)
    parser.add_argument("--cudnn_benchmark", action="store_true")
    parser.add_argument("--compare_cudnn_benchmark", action="store_true")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--out_json", default="")
    args = parser.parse_args()

    if args.export_weights:
        torch.manual_seed(42)
        m = build_model(args.model, args.config)
        use_safetensors = args.export_format == "safetensors" or (
            args.export_format == "auto"
            and args.export_weights.endswith(".safetensors")
        )
        use_ckpt = args.export_format == "ckpt" or (
            args.export_format == "auto" and args.export_weights.endswith(".ckpt")
        )
        if use_safetensors:
            save_safetensors(args.export_weights, m.state_dict())
            fmt_name = "SAFETENSORS"
        elif use_ckpt:
            save_ckpt(args.export_weights, m.state_dict())
            fmt_name = "CKPT"
        else:
            save_itvt(args.export_weights, m.state_dict())
            fmt_name = "ITVT"
        print(
            f"Exported {len(m.state_dict())} tensors ({fmt_name}) for {args.model} -> {args.export_weights}"
        )
        return

    summary = {"alignment": [], "pytorch_benchmark": []}
    if args.align:
        tmp_root = tempfile.mkdtemp(prefix="infinitrain_align_")
        try:
            for dev in args.devices:
                if dev == "cuda" and not torch.cuda.is_available():
                    print("CUDA not available; skipping cuda alignment")
                    continue
                bin_path = args.cpu_bin if dev == "cpu" else args.cuda_bin
                summary["alignment"].extend(
                    align_operators(bin_path, args.config, dev, tmp_root)
                )
                summary["alignment"].extend(
                    align_models(bin_path, args.config, dev, tmp_root)
                )
                print(f"[{dev.upper()}] All alignment assertions PASSED!")
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    if args.benchmark:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        summary["pytorch_benchmark"] = benchmark_pytorch(
            args.config,
            dev,
            steps=args.bench_steps,
            image_size=args.image_size,
            cifar_stem_override=args.cifar_stem,
            batch_sizes=args.bench_batch_sizes,
            cudnn_benchmark=args.cudnn_benchmark,
            compare_cudnn_benchmark=args.compare_cudnn_benchmark,
        )
        for row in summary["pytorch_benchmark"]:
            extra = ""
            if "cudnn_autotune_imgs_per_sec" in row:
                extra = (
                    f" | autotune_step={row['cudnn_autotune_step_ms']:.3f}ms "
                    f"autotune_imgs/s={row['cudnn_autotune_imgs_per_sec']:.1f} "
                    f"autotune_peak_mb={row['cudnn_autotune_peak_mem_mb']:.1f}"
                )
            print(
                f"[PyTorch {dev}] {row['model']} {row['dtype']} bs={row['batch_size']} "
                f"img={row['image_size']} step={row['avg_step_ms']:.3f}ms "
                f"imgs/s={row['imgs_per_sec']:.1f} peak_mb={row['peak_mem_mb']:.1f}{extra}"
            )

    if args.train_pytorch:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        summary["pytorch_train"] = train_pytorch_cifar10(
            model_name=args.model,
            config_path=args.config,
            data_dir=args.data_dir,
            device=dev,
            dtype_name=args.dtype,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            augment=not args.no_augment,
            seed=args.seed,
            num_workers=args.num_workers,
            cudnn_benchmark=args.cudnn_benchmark,
        )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved results to {args.out_json}")


if __name__ == "__main__":
    main()
