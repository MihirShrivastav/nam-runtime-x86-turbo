#!/usr/bin/env python3
"""Interleaved same-runner A/B benchmark comparison between two nam_bench binaries.

Runs base (A) and head (B) alternating (A, B, A, B, ...) across N rounds on the same
machine so thermal drift and shared-CI VM noise cancel out. Reports median p50 for
each binary, the median per-round speedup (base / head), and head's speedup vs NAM Core.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile


def run_once(binary, model, buffers, seconds, oversampling, out_json):
    cmd = [
        binary,
        "--model", model,
        "--buffers", buffers,
        "--runs", "1",
        "--seconds", str(seconds),
        "--oversampling", str(oversampling),
        "--json", out_json,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        sys.stderr.write(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n")
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        sys.exit(proc.returncode)
    with open(out_json, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-bin", required=True)
    ap.add_argument("--head-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--buffers", default="32,64,128,256")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=1.5)
    ap.add_argument("--oversampling", type=int, default=1)
    ap.add_argument("--base-label", default="Base")
    ap.add_argument("--head-label", default="Head")
    args = ap.parse_args()

    by_key = {}
    order = []

    with tempfile.TemporaryDirectory() as tmp:
        base_json = os.path.join(tmp, "base.json")
        head_json = os.path.join(tmp, "head.json")
        for r in range(args.rounds):
            # Alternate order (A,B then B,A) across rounds to cancel monotonic thermal drift.
            if r % 2 == 0:
                b_data = run_once(args.base_bin, args.model, args.buffers, args.seconds, args.oversampling, base_json)
                h_data = run_once(args.head_bin, args.model, args.buffers, args.seconds, args.oversampling, head_json)
            else:
                h_data = run_once(args.head_bin, args.model, args.buffers, args.seconds, args.oversampling, head_json)
                b_data = run_once(args.base_bin, args.model, args.buffers, args.seconds, args.oversampling, base_json)

            b_map = {(row["model"], row["variant"], row["buffer"]): row for row in b_data["rows"]}
            for row in h_data["rows"]:
                key = (row["model"], row["variant"], row["buffer"])
                if key not in b_map:
                    continue
                if key not in by_key:
                    order.append(key)
                    by_key[key] = {
                        "block_us": row["block_us"],
                        "base_p50": [],
                        "head_p50": [],
                        "ratio": [],
                        "head_vs_nam": [],
                    }
                bp = b_map[key]["ours_p50_us"]
                hp = row["ours_p50_us"]
                by_key[key]["base_p50"].append(bp)
                by_key[key]["head_p50"].append(hp)
                by_key[key]["ratio"].append(bp / hp if hp > 0 else 0.0)
                if row.get("speedup", 0.0) > 0:
                    by_key[key]["head_vs_nam"].append(row["speedup"])

    os_str = f", {args.oversampling}x oversampling" if args.oversampling > 1 else ""
    print(f"Interleaved A/B ({args.rounds} rounds x {args.seconds:.1f}s{os_str}): `{args.base_label}` vs `{args.head_label}`\n")
    print(f"| Model | Variant | Buffer | {args.base_label} p50 (us) | {args.head_label} p50 (us) | Speed-up (B vs A) | Head vs NAM Core | Head RTF |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for key in order:
        model, variant, buf = key
        d = by_key[key]
        bp = statistics.median(d["base_p50"])
        hp = statistics.median(d["head_p50"])
        ratio = statistics.median(d["ratio"])
        pct = (ratio - 1.0) * 100.0
        nam_str = f"{statistics.median(d['head_vs_nam']):.2f}x" if d["head_vs_nam"] else "—"
        rtf = d["block_us"] / hp if hp > 0 else 0.0
        sign = "+" if pct >= 0 else ""
        print(f"| {model} | {variant} | {buf} | {bp:.2f} | {hp:.2f} | **{ratio:.3f}x ({sign}{pct:.1f}%)** | {nam_str} | {rtf:.1f}x |")


if __name__ == "__main__":
    main()
