#!/usr/bin/env python3
"""Parse InfiniTrain + PyTorch benchmark/profiling/training logs into Markdown tables."""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import re
from typing import Any

BENCH_RE = re.compile(
    r"\[Benchmark\]\s+model=(\S+)\s+\|\s+device=(\S+)\s+\|\s+dtype=(\S+)\s+\|"
    r"\s+mode=(\S+)\s+\|\s+dp=(\d+)\s+\|\s+bs=(\d+)\s+\|\s+img=(\d+)\s+\|"
    r"\s+steps=(\d+)\s+\|\s+avg_step_ms=([\d.]+)\s+\|\s+imgs/s=([\d.]+)\s+\|"
    r"\s+peak_used_mb=(\d+)\s+\|\s+peak_reserved_mb=(\d+)"
)
_NUM_OR_NAN = r"(?:[-+]?(?:\d+(?:\.\d*)?|\.\d+)|nan|inf)"
EPOCH_RE = re.compile(
    rf"\[Epoch\s+(\d+)/(\d+)\]\s+lr=([\d.]+)\s+\|\s+train_loss=({_NUM_OR_NAN})\s+\|"
    rf"\s+test_loss=({_NUM_OR_NAN})\s+\|\s+test_acc=([\d.]+)%\s+\|"
    r"\s+throughput=([\d.]+)\s+imgs/s\s+\|\s+peak_used=(\d+)\s+MB\s+\|"
    r"\s+peak_reserved=(\d+)\s+MB",
    re.IGNORECASE,
)
DONE_RE = re.compile(
    r"Training complete\.\s+best_test_acc=([\d.]+)%\s+total_time=([\d.]+)s\s+"
    r"peak_used_mb=(\d+)\s+peak_reserved_mb=(\d+)"
)
GLOG_TS_RE = re.compile(
    r"^[IWEF](\d{4})(\d{2})(\d{2})\s+(\d{2}):(\d{2}):(\d{2})\.(\d{6})"
)


def parse_benchmark_lines(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = BENCH_RE.search(line)
            if not m:
                continue
            prefix = line[: m.start()].strip()
            stage_match = re.search(r"STAGE=(\S+)", prefix)
            rows.append(
                {
                    "stage": stage_match.group(1) if stage_match else "",
                    "model": m.group(1),
                    "device": m.group(2),
                    "dtype": m.group(3),
                    "mode": m.group(4),
                    "dp": int(m.group(5)),
                    "bs": int(m.group(6)),
                    "img": int(m.group(7)),
                    "steps": int(m.group(8)),
                    "avg_step_ms": float(m.group(9)),
                    "imgs_per_sec": float(m.group(10)),
                    "peak_used_mb": int(m.group(11)),
                    "peak_reserved_mb": int(m.group(12)),
                }
            )
    return rows


def _parse_glog_ts(line: str) -> datetime.datetime | None:
    tm = GLOG_TS_RE.match(line)
    if not tm:
        return None
    return datetime.datetime(
        int(tm.group(1)),
        int(tm.group(2)),
        int(tm.group(3)),
        int(tm.group(4)),
        int(tm.group(5)),
        int(tm.group(6)),
        int(tm.group(7)),
    )


def parse_train_log(path: str) -> dict[str, Any] | None:
    if not os.path.exists(path):
        return None
    epochs: list[dict[str, Any]] = []
    done_info: dict[str, Any] | None = None
    first_ts: datetime.datetime | None = None
    last_ts: datetime.datetime | None = None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ts = _parse_glog_ts(line)
            if ts is not None:
                if first_ts is None:
                    first_ts = ts
                last_ts = ts
            em = EPOCH_RE.search(line)
            if em:
                epochs.append(
                    {
                        "epoch": int(em.group(1)),
                        "total_epochs": int(em.group(2)),
                        "lr": float(em.group(3)),
                        "train_loss": float(em.group(4)),
                        "test_loss": float(em.group(5)),
                        "test_acc": float(em.group(6)),
                        "throughput": float(em.group(7)),
                        "peak_used_mb": int(em.group(8)),
                        "peak_reserved_mb": int(em.group(9)),
                    }
                )
            dm = DONE_RE.search(line)
            if dm:
                done_info = {
                    "best_test_acc": float(dm.group(1)),
                    "total_time": float(dm.group(2)),
                    "peak_used_mb": int(dm.group(3)),
                    "peak_reserved_mb": int(dm.group(4)),
                }
    if not epochs and not done_info:
        return None
    last = epochs[-1] if epochs else {}
    wall_time_s = (
        (last_ts - first_ts).total_seconds()
        if first_ts is not None and last_ts is not None
        else 0.0
    )
    avg_ep = wall_time_s / len(epochs) if epochs and wall_time_s > 0.0 else 0.0
    avg_ips = sum(e["throughput"] for e in epochs) / len(epochs) if epochs else 0.0
    res: dict[str, Any] = {
        "file": os.path.basename(path),
        "epochs": len(epochs),
        "final_train_loss": last.get("train_loss", 0.0),
        "final_test_loss": last.get("test_loss", 0.0),
        "final_test_acc": last.get("test_acc", 0.0),
        "best_test_acc": (max(e["test_acc"] for e in epochs) if epochs else 0.0),
        "avg_imgs_per_sec": avg_ips,
        "avg_epoch_s": avg_ep,
        "total_time": wall_time_s,
        "peak_used_mb": (max(e["peak_used_mb"] for e in epochs) if epochs else 0),
        "peak_reserved_mb": (
            max(e["peak_reserved_mb"] for e in epochs) if epochs else 0
        ),
    }
    if done_info:
        res.update(done_info)
    return res


def summarize_alignment(results_dir: str) -> list[str]:
    lines: list[str] = ["## 1. PyTorch Numerical Alignment", ""]
    align_files = sorted(glob.glob(os.path.join(results_dir, "align*.json")))
    if not align_files:
        lines.append("_No alignment JSON found._")
        lines.append("")
        return lines
    with open(align_files[0], "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data.get("alignment", [])
    lines.append(f"- Source: `{os.path.basename(align_files[0])}`")
    lines.append(f"- Total verified items: **{len(items)}**")
    lines.append("")
    return lines


def summarize_benchmarks(results_dir: str) -> list[str]:
    lines: list[str] = ["## 2. Throughput & Memory Benchmarks", ""]
    pt_rows: list[dict[str, Any]] = []
    for p in sorted(glob.glob(os.path.join(results_dir, "pt_bench_*.json"))):
        with open(p, "r", encoding="utf-8") as f:
            pt_rows.extend(json.load(f).get("pytorch_benchmark", []))
    pt_map = {
        (r["model"], r["dtype"], r["batch_size"], r.get("image_size", 32)): r
        for r in pt_rows
    }

    it_rows = parse_benchmark_lines(
        os.path.join(results_dir, "it_bench_32.log")
    ) + parse_benchmark_lines(os.path.join(results_dir, "it_bench_224.log"))
    ddp_rows = parse_benchmark_lines(os.path.join(results_dir, "ddp_bench_32.log"))
    all_rows = it_rows + ddp_rows
    if not all_rows:
        lines.append("_No benchmark logs found._")
        lines.append("")
        return lines

    it_1gpu_map = {
        (r["model"], r["dtype"], r["bs"], r["img"], r["mode"]): r
        for r in it_rows
        if r["dp"] == 1
    }
    has_autotune = any("cudnn_autotune_imgs_per_sec" in r for r in pt_rows)

    header = (
        "| Model | Dtype | Img | DP | Per-Rank BS | Mode | Step (ms) | "
        "Throughput (img/s) | Peak Used (MB) | PyTorch (img/s) | Speed IT/PT / Scaling | "
    )
    sep = "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|"
    if has_autotune:
        header += "PT Autotune (img/s) | IT/PT(AT) | "
        sep += "---:|---:|"
    header += "PT Peak (MB) | Mem IT/PT |"
    sep += "---:|---:|"
    lines.append(header)
    lines.append(sep)
    for r in all_rows:
        pt = pt_map.get((r["model"], r["dtype"], r["bs"], r["img"]))
        if r["dp"] > 1:
            pt_ips = f"{pt['imgs_per_sec']:.1f} (1-GPU ref)" if pt else "-"
            it1 = it_1gpu_map.get(
                (r["model"], r["dtype"], r["bs"], r["img"], r["mode"])
            )
            ratio = (
                f"Weak {r['imgs_per_sec'] / it1['imgs_per_sec']:.2f}x (vs 1-GPU IT)"
                if it1 and it1["imgs_per_sec"] > 0
                else "-"
            )
        else:
            pt_ips = f"{pt['imgs_per_sec']:.1f}" if pt else "-"
            ratio = (
                f"{r['imgs_per_sec'] / pt['imgs_per_sec']:.2f}x"
                if pt and pt["imgs_per_sec"] > 0
                else "-"
            )
        pt_mem = (
            f"{pt['peak_mem_mb']:.1f}" if pt and pt.get("peak_mem_mb", 0) > 0 else "-"
        )
        mem_ratio = (
            f"{r['peak_used_mb'] / pt['peak_mem_mb']:.2f}x"
            if pt and pt.get("peak_mem_mb", 0) > 0
            else "-"
        )
        row_str = (
            f"| {r['model']} | {r['dtype']} | {r['img']} | {r['dp']} | {r['bs']} | "
            f"{r['mode']} | {r['avg_step_ms']:.3f} | {r['imgs_per_sec']:.1f} | "
            f"{r['peak_used_mb']} | {pt_ips} | {ratio} | "
        )
        if has_autotune:
            if pt and "cudnn_autotune_imgs_per_sec" in pt:
                at_ips = pt["cudnn_autotune_imgs_per_sec"]
                at_ips_str = (
                    f"{at_ips:.1f} (1-GPU ref)" if r["dp"] > 1 else f"{at_ips:.1f}"
                )
                at_ratio = (
                    f"{r['imgs_per_sec'] / at_ips:.2f}x"
                    if r["dp"] == 1 and at_ips > 0
                    else "-"
                )
            else:
                at_ips_str = "-"
                at_ratio = "-"
            row_str += f"{at_ips_str} | {at_ratio} | "
        row_str += f"{pt_mem} | {mem_ratio} |"
        lines.append(row_str)
    lines.append("")

    wf_rows = parse_benchmark_lines(os.path.join(results_dir, "waterfall_ablation.log"))
    if wf_rows:
        lines.extend(["## 3. Waterfall Optimization Ablation (bs=128)", ""])
        lines.append(
            "| Stage | Model | Dtype | Mode | Step (ms) | Throughput (img/s) | Peak Used (MB) |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|")
        for r in wf_rows:
            lines.append(
                f"| {r['stage']} | {r['model']} | {r['dtype']} | {r['mode']} | "
                f"{r['avg_step_ms']:.3f} | {r['imgs_per_sec']:.1f} | {r['peak_used_mb']} |"
            )
        lines.append("")
    return lines


def summarize_profiling(results_dir: str) -> list[str]:
    lines: list[str] = [
        "## 4. Pure-Training Steady-State Operator Profiling",
        "",
    ]
    prof_files = sorted(glob.glob(os.path.join(results_dir, "prof_*.report*")))
    if not prof_files:
        lines.append("_No profiler reports found._")
        lines.append("")
        return lines
    for pf in prof_files:
        lines.append(f"### `{os.path.basename(pf)}`")
        lines.append("")
        lines.append("```text")
        with open(pf, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read().splitlines()
        lines.extend(content[:25])
        lines.append("```")
        lines.append("")
    return lines


def summarize_training(results_dir: str) -> list[str]:
    lines: list[str] = ["## 5. End-to-End Convergence Results", ""]
    train_logs = sorted(glob.glob(os.path.join(results_dir, "train_*.log")))
    pt_jsons = sorted(glob.glob(os.path.join(results_dir, "pt_train_*.json")))
    if not train_logs and not pt_jsons:
        lines.append("_No training logs found._")
        lines.append("")
        return lines

    lines.append(
        "| Run | Epochs | Final Train Loss | Final Test Acc | Best Test Acc | "
        "Avg IPS | Avg Epoch (s) | Total Wall (s) | Peak Used (MB) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tl in train_logs:
        parsed = parse_train_log(tl)
        if not parsed:
            continue
        lines.append(
            f"| `{parsed['file']}` | {parsed['epochs']} | "
            f"{parsed['final_train_loss']:.4f} | {parsed['final_test_acc']:.2f}% | "
            f"{parsed.get('best_test_acc', parsed['final_test_acc']):.2f}% | "
            f"{parsed.get('avg_imgs_per_sec', 0.0):.1f} | "
            f"{parsed['avg_epoch_s']:.2f} | {parsed.get('total_time', 0.0):.2f} | "
            f"{parsed.get('peak_used_mb', 0)} |"
        )
    for pj in pt_jsons:
        with open(pj, "r", encoding="utf-8") as f:
            res = json.load(f).get("pytorch_train", {})
        if not res:
            continue
        hist = res.get("history", [])
        last_h = hist[-1] if hist else {}
        ep_times = [h["epoch_time_s"] for h in hist if "epoch_time_s" in h]
        avg_ep = sum(ep_times) / len(ep_times) if ep_times else 0.0
        total_t = res.get("total_time_s", sum(ep_times))
        avg_ips = (
            sum(h.get("imgs_per_sec", 0.0) for h in hist) / len(hist) if hist else 0.0
        )
        final_acc = res.get("final_test_acc", last_h.get("test_acc", 0.0))
        best_acc = res.get(
            "best_test_acc",
            max((h.get("test_acc", 0.0) for h in hist), default=0.0),
        )
        peak_mem = res.get(
            "peak_mem_mb",
            max((h.get("peak_mem_mb", 0.0) for h in hist), default=0.0),
        )
        lines.append(
            f"| PyTorch `{res.get('model')}` `{res.get('dtype')}` | "
            f"{res.get('epochs', 0)} | {last_h.get('train_loss', 0.0):.4f} | "
            f"{final_acc:.2f}% | {best_acc:.2f}% | {avg_ips:.1f} | "
            f"{avg_ep:.2f} | {total_t:.2f} | {peak_mem:.1f} |"
        )
    lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--out_md", default="")
    args = parser.parse_args()

    sections = [
        "# InfiniTrain Vision Experiment Summary",
        "",
        *summarize_alignment(args.results_dir),
        *summarize_benchmarks(args.results_dir),
        *summarize_profiling(args.results_dir),
        *summarize_training(args.results_dir),
    ]
    md = "\n".join(sections)
    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"Wrote Markdown summary to {args.out_md}")
    else:
        print(md)


if __name__ == "__main__":
    main()
