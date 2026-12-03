# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE.cannbot-dsl under implementation/cannbot-dsl for the full text of the License.

"""Benchmark ``mixed_quant_sparse_flash_mla_dsl`` on the FlashMLA/DeepSelect report shapes.

Runs the DSV4.1 mixed-quant sparse MLA operator (``cannbot_dsl`` backend) on the
same decode/prefill geometry as the reference FlashMLA/DeepSelect benchmark
report, so the two can be compared row by row. Data packing mirrors the
reference test ``test_mixed_quant_sparse_flash_mla_dsl.py``: FP8 E4M3 or packed
FP4 E2M1 codes plus inline BF16 scales in one byte row, physical pages shuffled
behind a block table.

Report row -> operator API mapping
    decode:  s_q=4 query tokens per request, batch in {64,128,256,512},
             h_q in {64,128}, candidate pools s_kv in {256,2048}.
             fp8 mode: one FP8 side, topk 640, block 256 (pool must cover topk,
             so pool 256 is dropped for this mode).
             fp8_fp4 mode: FP8 main topk 128 (block 256) + FP4 extra topk 512
             (block 64) = 640 attended tokens per query, matching the report's
             "per-token actual KV = 640".
             varlen: per-request KV lengths sweep min/median/max
             4/259/617 (pool 256) and 4/2069/4936 (pool 2048), expressed as a
             ragged per-row ``ori_topk_length``; the query side stays uniform
             s_q (this operator is always row-varlen on the KV side via
             sparse indices).
    prefill: T=4096 query tokens, KV pools {4096,8192,32768}, topk 640,
             block 256, attention sinks, FP8 KV; an fp8_fp4 variant (128+512)
             is included because the kernel is mixed-quant specialised.
    h_q=128: printed as SKIPPED -- the DSL kernel compiles N1=64 query heads.

Metric conventions (identical to the report)
    FLOP    = 4 * T * h_q * topk_nominal * D   (QK^T + PV, 2 FLOP per MAC)
    TFLOP/s = FLOP / latency; GB/s = moved bytes / latency (Q, KV rows,
              indices, block tables, out; LSE is not counted because timing
              runs with return_softmax_lse=False)
    MFU%    = TFLOP/s / 432 (``get_bf16_tflops_limit()`` on Ascend 950DT)
    latency = torch.npu.Event device time in us, averaged over ``--active``
              iterations after ``--warmup`` iterations; the metadata op is
              excluded unless ``--time-metadata``. FLOP/byte accounting uses
              nominal topk (report convention), even on varlen rows whose
              short rows attend fewer tokens.

The first call per shape contract JIT-compiles the DSL kernel (can take
minutes); warmup absorbs it and the compiled kernel is cached in-process.

Usage:
    python bench_mixed_quant_sparse_flash_mla.py                  # full matrix
    python bench_mixed_quant_sparse_flash_mla.py --quick          # one smoke row
    python bench_mixed_quant_sparse_flash_mla.py --csv bench.csv --check none
"""

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_ROOT / "python" / "sgl_kernel_npu"))
sys.path.insert(0, str(_ROOT))

import torch  # noqa: E402
import torch_npu  # noqa: E402,F401

# Report constants.
PEAK_BF16_TFLOPS = 432.0
FLOP_PER_MAC = 2.0
D = 512
HEADS_Q_KERNEL = 64  # The DSL kernel compiles N1=64; h_q=128 rows are skipped.
KV_ROW_BYTES_ORI = 544  # 512 FP8 bytes + 32 scale bytes.
KV_ROW_BYTES_CMP = 320  # 256 packed FP4 bytes + 64 scale bytes.
INDEX_BYTES = 4
BF16_BYTES = 2

DECODE_BATCHES = (64, 128, 256, 512)
DECODE_SQ = 4
DECODE_POOLS = (256, 2048)
DECODE_ORI_BLOCK = 256
DECODE_CMP_BLOCK = 64
DECODE_ORI_TOPK = 128
DECODE_CMP_TOPK = 512
DECODE_FP8_TOPK = 640
REPORT_HEADS = (64, 128)
VARLEN_SEQLENS = {256: (4, 259, 617), 2048: (4, 2069, 4936)}
PREFILL_SQ = 4096
PREFILL_POOLS = (4096, 8192, 32768)
PREFILL_BLOCK = 256


@dataclass(frozen=True)
class RowSpec:
    group: str  # "decode" or "prefill"
    dtype: str  # "fp8" or "fp8_fp4"
    batch: int
    seq_q: int  # Query tokens per request (T = batch * seq_q).
    heads: int
    pool_ori: int  # Original (FP8) candidate tokens per request.
    block_ori: int
    ori_topk: int
    pool_cmp: int  # 0 disables the compressed (FP4) side.
    block_cmp: int
    cmp_topk: int
    varlen: tuple | None  # Per-request KV length (min, median, max), or None.

    @property
    def tokens(self):
        return self.batch * self.seq_q

    @property
    def topk_nominal(self):
        return self.ori_topk + self.cmp_topk

    def label(self):
        sides = f"topk{self.ori_topk}"
        blocks = f"blk{self.block_ori}"
        if self.cmp_topk:
            sides += f"+{self.cmp_topk}"
            blocks += f"+{self.block_cmp}"
        label = (
            f"{self.group}/{self.dtype}/b{self.batch}/sq{self.seq_q}"
            f"/pool{self.pool_ori}/hq{self.heads}/{blocks}/{sides}"
        )
        if self.varlen:
            label += f"/vl{self.varlen[0]}-{self.varlen[1]}-{self.varlen[2]}"
        return label


def build_rows(args):
    """Emit the report matrix; heads=128 rows are kept but skipped at run time."""
    rows = []
    for heads in args.heads:
        supported = heads == HEADS_Q_KERNEL
        if args.mode in ("all", "decode"):
            for batch in args.batches:
                if args.dtype in ("fp8", "both"):
                    for pool in args.pools:
                        if pool < DECODE_FP8_TOPK:
                            continue  # FP8-only topk 640 needs pool >= 640.
                        rows.append(_decode_row(args, supported, batch, heads, "fp8", pool))
                if args.dtype in ("fp8_fp4", "both"):
                    for pool in args.pools:
                        rows.append(
                            _decode_row(
                                args, supported, batch, heads, "fp8_fp4", pool
                            )
                        )
        if args.mode in ("all", "prefill"):
            for pool in args.prefill_pools:
                if args.dtype in ("fp8", "both"):
                    rows.append(
                        RowSpec(
                            "prefill", "fp8", 1, PREFILL_SQ, heads, pool,
                            PREFILL_BLOCK, DECODE_FP8_TOPK, 0, 0, 0, None,
                        )
                    )
                if args.dtype in ("fp8_fp4", "both"):
                    rows.append(
                        RowSpec(
                            "prefill", "fp8_fp4", 1, PREFILL_SQ, heads, pool,
                            PREFILL_BLOCK, DECODE_ORI_TOPK, DECODE_CMP_TOPK,
                            DECODE_CMP_BLOCK, DECODE_CMP_TOPK, None,
                        )
                    )
    if args.filter:
        rows = [row for row in rows if args.filter in row.label()]
    return rows


def _decode_row(args, supported, batch, heads, dtype, pool):
    if dtype == "fp8":
        spec = RowSpec(
            "decode", dtype, batch, args.decode_sq, heads, pool,
            args.ori_block, DECODE_FP8_TOPK, 0, 0, 0, None,
        )
    else:
        spec = RowSpec(
            "decode", dtype, batch, args.decode_sq, heads, pool,
            args.ori_block, args.ori_topk, DECODE_CMP_TOPK,
            args.cmp_block, args.cmp_topk, None,
        )
    if args.varlen in ("on", "both") and supported:
        lengths = VARLEN_SEQLENS.get(pool, (max(pool // 8, 4), pool // 2, pool))
        spec = RowSpec(
            spec.group, spec.dtype, spec.batch, spec.seq_q, spec.heads,
            spec.pool_ori, spec.block_ori, spec.ori_topk, spec.pool_cmp,
            spec.block_cmp, spec.cmp_topk, lengths,
        )
    return spec


def _pack_pool(rows, block_size, fp4, generator):
    """Pack one contiguous physical pool; mirrors the reference test's layout."""
    group = 16 if fp4 else 32
    row_bytes = KV_ROW_BYTES_CMP if fp4 else KV_ROW_BYTES_ORI
    scales = (
        0.125 + torch.rand((rows, D // group), generator=generator) * 0.375
    ).bfloat16()
    if fp4:
        codes = torch.randint(0, 16, (rows, D), generator=generator, dtype=torch.uint8)
        encoded = codes[..., 0::2] | (codes[..., 1::2] << 4)
    else:
        values = (torch.randn((rows, D), generator=generator) * 2).to(
            torch.float8_e4m3fn
        )
        encoded = values.view(torch.uint8)
    packed = torch.cat((encoded, scales.view(torch.uint8)), dim=-1)
    return packed.reshape(rows // block_size, block_size, row_bytes)


def _unique_indices(rows, pool, topk, generator):
    """Per-row unique sorted token ids in [0, pool); identity when topk == pool."""
    if topk >= pool:
        return (
            torch.arange(pool, dtype=torch.int32)
            .view(1, 1, -1)
            .expand(rows, 1, pool)
            .contiguous()
        )
    weights = torch.rand((rows, pool), generator=generator)
    return weights.topk(topk, dim=-1).indices.int()


def generate_inputs(spec, generator):
    """Build NPU inputs for one row; returns (kwargs, actual_attended_mean)."""
    tokens = spec.tokens
    with torch.device("cpu"):
        q = (torch.randn(tokens, spec.heads, D, generator=generator) * 0.25).bfloat16()
        sinks = torch.randn(spec.heads, generator=generator)
        cu_seqlens_q = (
            torch.arange(spec.batch + 1, dtype=torch.int32) * spec.seq_q
        )
        # Per-request KV lengths: half the batch sweeps [min, median] and half
        # [median, max], interleaved so neighbours differ (mixed-length batch).
        lengths = None
        if spec.varlen:
            lo, med, hi = spec.varlen
            low = lo + (med - lo) * torch.rand(spec.batch // 2, generator=generator)
            high = med + (hi - med) * torch.rand(spec.batch - spec.batch // 2, generator=generator)
            lengths = torch.stack((low, high), dim=1).reshape(-1).round().int()
        pages_ori = -(-spec.pool_ori // spec.block_ori)
        ori_kv = _pack_pool(
            spec.batch * pages_ori * spec.block_ori, spec.block_ori, False, generator
        ).unsqueeze(2)  # [P, block, 1, row_bytes] like the reference test.
        ori_table = (
            torch.randperm(spec.batch * pages_ori, generator=generator)
            .reshape(spec.batch, pages_ori)
            .int()
        )
        ori_indices = _unique_indices(tokens, spec.pool_ori, spec.ori_topk, generator)
        if lengths is None:
            ori_topk_length = torch.full((tokens, 1), spec.ori_topk, dtype=torch.int32)
            attended = spec.ori_topk
        else:
            per_row = torch.clamp(
                lengths.repeat_interleave(spec.seq_q).unsqueeze(1),
                max=spec.ori_topk,
            )
            ori_topk_length = per_row.int()
            attended = float(per_row.float().mean())
        kwargs = dict(
            q=q,
            sinks=sinks,
            cu_seqlens_q=cu_seqlens_q,
            quant_mode=1,
            ori_kv=ori_kv,
            ori_block_table=ori_table,
            ori_sparse_indices=ori_indices,
            ori_topk_length=ori_topk_length,
        )
        if spec.cmp_topk:
            pages_cmp = -(-spec.pool_cmp // spec.block_cmp)
            cmp_kv = _pack_pool(
                spec.batch * pages_cmp * spec.block_cmp,
                spec.block_cmp,
                True,
                generator,
            ).unsqueeze(2)
            cmp_table = (
                torch.randperm(spec.batch * pages_cmp, generator=generator)
                .reshape(spec.batch, pages_cmp)
                .int()
            )
            kwargs.update(
                cmp_kv=cmp_kv,
                cmp_block_table=cmp_table,
                cmp_sparse_indices=_unique_indices(
                    tokens, spec.pool_cmp, spec.cmp_topk, generator
                ),
                cmp_topk_length=torch.full(
                    (tokens, 1), spec.cmp_topk, dtype=torch.int32
                ),
            )
            attended += spec.cmp_topk
    kwargs = {
        key: value.npu() if isinstance(value, torch.Tensor) else value
        for key, value in kwargs.items()
    }
    return kwargs, attended


def run_config_check(spec, args, generator):
    """Compare one row against the CPU torch_native reference before timing."""
    from sgl_kernel_npu.operators.attention import (
        mixed_quant_sparse_flash_mla_dsl as op,
        mixed_quant_sparse_flash_mla_metadata_dsl as metadata_op,
    )
    from tests.python.utils.accuracy import assert_accuracy
    from tests.python.utils.standards import AccuracyStandard

    kwargs, _ = generate_inputs(spec, generator)
    kwargs["return_softmax_lse"] = True
    zeros = torch.zeros_like(kwargs["ori_topk_length"])
    kwargs["metadata"] = metadata_op(
        kwargs["ori_topk_length"],
        kwargs.get("cmp_topk_length", zeros),
        cu_seqlens_q=kwargs["cu_seqlens_q"],
        num_heads_q=spec.heads,
        num_heads_kv=1,
        head_dim=D,
        quant_mode=1,
        has_ori_kv=True,
        has_cmp_kv=spec.cmp_topk > 0,
    )
    kwargs["out"] = torch.empty_like(kwargs["q"])
    kwargs["lse"] = torch.empty((1, spec.tokens, spec.heads), dtype=torch.float32)
    op(**kwargs, impl=args.impl)
    ref_kwargs = dict(kwargs)
    ref_kwargs["out"] = torch.empty_like(kwargs["q"])
    ref_kwargs["lse"] = torch.empty_like(kwargs["lse"])
    op(**ref_kwargs, impl="torch_native")
    assert_accuracy(kwargs["out"], ref_kwargs["out"])
    assert_accuracy(
        kwargs["lse"],
        ref_kwargs["lse"],
        {"torch.float32": AccuracyStandard(atol=2e-4, rtol=2e-4)},
    )


def time_op(call, warmup, active):
    """NPU event timing in us, one synchronize per iteration."""
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    samples = []
    for _ in range(active):
        start.record()
        call()
        end.record()
        torch.npu.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return samples


def moved_bytes(spec):
    """Bytes per iteration: Q, out, KV rows, indices, block tables (no LSE)."""
    tokens = spec.tokens
    io = tokens * spec.heads * D * BF16_BYTES * 2  # q read + out write
    kv = tokens * spec.ori_topk * KV_ROW_BYTES_ORI
    indices = tokens * spec.ori_topk * INDEX_BYTES
    tables = spec.batch * (-(-spec.pool_ori // spec.block_ori)) * INDEX_BYTES
    if spec.cmp_topk:
        kv += tokens * spec.cmp_topk * KV_ROW_BYTES_CMP
        indices += tokens * spec.cmp_topk * INDEX_BYTES
        tables += spec.batch * (-(-spec.pool_cmp // spec.block_cmp)) * INDEX_BYTES
    return io + kv + indices + tables


def benchmark_row(spec, args, generator):
    from sgl_kernel_npu.operators.attention import (
        mixed_quant_sparse_flash_mla_dsl as op,
        mixed_quant_sparse_flash_mla_metadata_dsl as metadata_op,
    )

    kwargs, attended = generate_inputs(spec, generator)
    zeros = torch.zeros_like(kwargs["ori_topk_length"])
    metadata_args = (
        kwargs["ori_topk_length"],
        kwargs.get("cmp_topk_length", zeros),
    )
    metadata_kwargs = dict(
        cu_seqlens_q=kwargs["cu_seqlens_q"],
        num_heads_q=spec.heads,
        num_heads_kv=1,
        head_dim=D,
        quant_mode=1,
        has_ori_kv=True,
        has_cmp_kv=spec.cmp_topk > 0,
    )
    metadata = metadata_op(*metadata_args, **metadata_kwargs)
    kwargs["metadata"] = metadata
    kwargs["out"] = torch.empty_like(kwargs["q"])
    kwargs["lse"] = torch.empty((0,), dtype=torch.float32).npu()

    static = dict(kwargs)

    def call():
        op(**static, impl=args.impl)

    if args.time_metadata:

        def call():
            metadata_op(*metadata_args, **metadata_kwargs)
            op(**static, impl=args.impl)

    samples = time_op(call, args.warmup, args.active)
    average_us = sum(samples) / len(samples)
    flops = FLOP_PER_MAC * 2 * spec.tokens * spec.heads * spec.topk_nominal * D
    tflops = flops / average_us / 1e6
    gbps = moved_bytes(spec) / average_us / 1e3
    mfu = 100.0 * tflops / PEAK_BF16_TFLOPS
    return {
        "label": spec.label(),
        "group": spec.group,
        "dtype": spec.dtype,
        "batch": spec.batch,
        "seq_q_per_req": spec.seq_q,
        "tokens": spec.tokens,
        "heads": spec.heads,
        "pool_ori": spec.pool_ori,
        "block_ori": spec.block_ori,
        "ori_topk": spec.ori_topk,
        "pool_cmp": spec.pool_cmp,
        "block_cmp": spec.block_cmp,
        "cmp_topk": spec.cmp_topk,
        "varlen": "-".join(map(str, spec.varlen)) if spec.varlen else "",
        "attended_mean": round(attended, 1),
        "warmup": args.warmup,
        "active": args.active,
        "avg_us": round(average_us, 1),
        "min_us": round(min(samples), 1),
        "tflops": round(tflops, 1),
        "gbps": round(gbps, 0),
        "mfu_pct": round(mfu, 1),
        "impl": args.impl,
        "device": str(torch.npu.current_device()),
        "device_name": torch.npu.get_device_name(),
    }


def parse_ints(text):
    values = tuple(int(item) for item in text.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected a comma-separated integer list")
    return values


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mode", choices=("all", "decode", "prefill"), default="all")
    parser.add_argument("--dtype", choices=("fp8", "fp8_fp4", "both"), default="both")
    parser.add_argument("--batches", type=parse_ints, default=DECODE_BATCHES)
    parser.add_argument("--decode-sq", type=int, default=DECODE_SQ)
    parser.add_argument("--pools", type=parse_ints, default=DECODE_POOLS)
    parser.add_argument("--prefill-pools", type=parse_ints, default=PREFILL_POOLS)
    parser.add_argument("--ori-block", type=int, default=DECODE_ORI_BLOCK)
    parser.add_argument("--cmp-block", type=int, default=DECODE_CMP_BLOCK)
    parser.add_argument("--ori-topk", type=int, default=DECODE_ORI_TOPK)
    parser.add_argument("--cmp-topk", type=int, default=DECODE_CMP_TOPK)
    parser.add_argument("--heads", type=parse_ints, default=REPORT_HEADS)
    parser.add_argument("--varlen", choices=("off", "on", "both"), default="both")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--active", type=int, default=30)
    parser.add_argument(
        "--check",
        choices=("smoke", "none", "all"),
        default="smoke",
        help="torch_native comparison: one small mixed row, none, or every row "
        "(all is slow: the reference runs on CPU row by row)",
    )
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--filter", default=None, help="Substring on row labels")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--time-metadata",
        action="store_true",
        help="Include the metadata op in the timed region",
    )
    parser.add_argument("--impl", default="cannbot_dsl")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="One small decode row instead of the full matrix",
    )
    args = parser.parse_args()
    if args.quick:
        args.mode = "decode"
        args.dtype = "fp8_fp4"
        args.batches = (64,)
        args.pools = (256,)
        args.heads = (HEADS_Q_KERNEL,)
        args.varlen = "off"
        args.active = min(args.active, 20)
    return args


def main():
    args = parse_args()
    torch.npu.set_device(args.device)

    from packaging.version import Version

    from sgl_kernel_npu.operators.utils.cann import detect_cann_version

    version = detect_cann_version()
    if not version:
        raise SystemExit("Could not detect the CANN version")
    if Version(version) < Version("9.2.0"):
        raise SystemExit(
            f"mixed_quant_sparse_flash_mla_dsl requires CANN >= 9.2.0 (found {version})"
        )
    print("== mixed_quant_sparse_flash_mla_dsl benchmark ==")
    print(f"torch {torch.__version__}, device {torch.npu.get_device_name()}")
    print(f"CANN {version}, peak {PEAK_BF16_TFLOPS:.0f} TFLOP/s (BF16), impl {args.impl}")
    print(
        "Conventions: FLOP=4*T*h_q*topk*D (2 FLOP/MAC), MFU=TFLOP/s/432, "
        "metadata op excluded unless --time-metadata"
    )

    generator = torch.Generator().manual_seed(args.seed)
    rows = build_rows(args)
    if not rows:
        raise SystemExit("No rows selected; relax --mode/--dtype/--filter")

    if args.check == "smoke":
        smoke = RowSpec(
            "decode", "fp8_fp4", 8, args.decode_sq, HEADS_Q_KERNEL, 256,
            args.ori_block, args.ori_topk, DECODE_CMP_TOPK,
            args.cmp_block, args.cmp_topk, None,
        )
        print(f"Accuracy gate vs torch_native on {smoke.label()} ...")
        run_config_check(smoke, args, generator)
        print("Accuracy gate passed")

    width = max(len(row.label()) for row in rows)
    header = f"{'row':<{width}}  {'avg_us':>9}  {'min_us':>9}  {'TFLOP/s':>8}  {'GB/s':>7}  {'MFU%':>6}"
    print(header)
    results = []
    for spec in rows:
        if spec.heads != HEADS_Q_KERNEL:
            print(f"{spec.label():<{width}}  SKIPPED: kernel compiles N1=64 q-heads only")
            continue
        if args.check == "all":
            print(f"  accuracy check vs torch_native on {spec.label()} ...")
            run_config_check(spec, args, generator)
        result = benchmark_row(spec, args, generator)
        results.append(result)
        print(
            f"{result['label']:<{width}}  {result['avg_us']:>9.1f}  "
            f"{result['min_us']:>9.1f}  {result['tflops']:>8.1f}  "
            f"{result['gbps']:>7.0f}  {result['mfu_pct']:>6.1f}"
        )

    if args.csv and results:
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print(f"CSV written: {args.csv}")


if __name__ == "__main__":
    main()
