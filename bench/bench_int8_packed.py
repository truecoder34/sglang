"""Microbenchmark: Arm64 INT8 i8mm packed-B vs unpacked (dense GEMM and MoE).

Not part of the test suite. Run on a native Arm64 Linux host that reports
FEAT_I8MM after building the CPU AOT kernel package:

    cd python/sglang/kernels/aot
    cp pyproject_cpu.toml pyproject.toml
    pip install --no-build-isolation .

    python bench/bench_int8_packed.py
"""

import time

import sgl_kernel  # noqa: F401
import torch

kernel = torch.ops.sgl_kernel


def cpu_summary() -> str:
    info = {"machine": "", "model": "", "part": "", "features": ""}
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
            for line in f:
                key, _, value = line.partition(":")
                key = key.strip()
                if key in ("model name", "Model") and not info["model"]:
                    info["model"] = value.strip()
                elif key == "CPU part" and not info["part"]:
                    info["part"] = value.strip()
                elif key in ("Features", "flags") and not info["features"]:
                    info["features"] = value.strip()
    except OSError:
        pass
    return (
        f"machine={info['machine'] or '?'} model={info['model'] or '?'} "
        f"cpu_part={info['part'] or '?'} i8mm={'i8mm' in info['features'].split()}"
    )


def timed(fn, warmup=10, reps=5, iters=50) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        samples.append((time.perf_counter() - t0) / iters)
    return min(samples)


def bench_dense(M: int, N: int, K: int) -> dict:
    A = torch.randn((M, K), dtype=torch.bfloat16) / 10
    B = torch.randint(-128, 128, (N, K), dtype=torch.int8)
    Bs = torch.rand(N) * 1e-2
    Bp = kernel.convert_weight_packed_i8mm(B)

    def run(packed: bool):
        return kernel.int8_scaled_mm_with_quant(
            A,
            Bp if packed else B,
            Bs,
            None,
            torch.bfloat16,
            False,  # is_vnni
            packed_b=packed,
        )

    raw = run(False)
    packed = run(True)
    torch.testing.assert_close(packed, raw, atol=2e-2, rtol=2e-2)

    t_raw = timed(lambda: run(False))
    t_packed = timed(lambda: run(True))
    flops = 2 * M * N * K
    return {
        "M": M,
        "N": N,
        "K": K,
        "raw_ms": t_raw * 1e3,
        "packed_ms": t_packed * 1e3,
        "raw_gflops": flops / t_raw / 1e9,
        "packed_gflops": flops / t_packed / 1e9,
        "speedup": t_raw / t_packed,
    }


def bench_moe(M: int, N: int, K: int, E: int, topk: int) -> dict:
    a = torch.randn((M, K), dtype=torch.bfloat16) / K**0.5
    w1 = torch.randint(-128, 128, (E, 2 * N, K), dtype=torch.int8)
    w2 = torch.randint(-128, 128, (E, K, N), dtype=torch.int8)
    w1_s = torch.rand(E, 2 * N) * 1e-2
    w2_s = torch.rand(E, K) * 1e-2
    score = torch.softmax(
        torch.randn(M, E, dtype=torch.bfloat16), dim=-1, dtype=torch.float32
    )
    topk_weight, topk_ids = torch.topk(score, topk)
    topk_ids = topk_ids.to(torch.int32)

    w1p = kernel.convert_weight_packed_i8mm(w1)
    w2p = kernel.convert_weight_packed_i8mm(w2)

    def run(packed: bool):
        return kernel.fused_experts_cpu(
            a,
            w1p if packed else w1,
            w2p if packed else w2,
            topk_weight,
            topk_ids,
            False,  # inplace
            1,  # CPUQuantMethod.INT8_W8A8
            w1_s,
            w2_s,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            False,  # is_vnni
            None,  # activation
            packed_b=packed,
        )

    raw = run(False)
    packed = run(True)
    torch.testing.assert_close(packed, raw, atol=3e-2, rtol=3e-2)

    t_raw = timed(lambda: run(False), warmup=5, reps=3, iters=20)
    t_packed = timed(lambda: run(True), warmup=5, reps=3, iters=20)
    flops = M * topk * 6 * N * K
    return {
        "M": M,
        "N": N,
        "K": K,
        "E": E,
        "topk": topk,
        "raw_ms": t_raw * 1e3,
        "packed_ms": t_packed * 1e3,
        "raw_gflops": flops / t_raw / 1e9,
        "packed_gflops": flops / t_packed / 1e9,
        "speedup": t_raw / t_packed,
    }


def main() -> None:
    torch.manual_seed(0)
    print(f"cpu: {cpu_summary()}")
    print(f"threads: {torch.get_num_threads()}")

    print("\n## Dense int8 scaled mm (bf16 activations)\n")
    print("| M | N | K | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |")
    print("|---|---|---|---|---|---|---|---|")
    for M in (1, 8, 64):
        r = bench_dense(M, 2048, 2048)
        print(
            f"| {r['M']} | {r['N']} | {r['K']} | {r['raw_ms']:.3f} | "
            f"{r['packed_ms']:.3f} | {r['raw_gflops']:.1f} | "
            f"{r['packed_gflops']:.1f} | {r['speedup']:.2f}x |"
        )

    print("\n## MoE fused_experts int8\n")
    print(
        "| M | N | K | E | topk | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    r = bench_moe(64, 2048, 2048, 8, 4)
    print(
        f"| {r['M']} | {r['N']} | {r['K']} | {r['E']} | {r['topk']} | "
        f"{r['raw_ms']:.3f} | {r['packed_ms']:.3f} | {r['raw_gflops']:.1f} | "
        f"{r['packed_gflops']:.1f} | {r['speedup']:.2f}x |"
    )


if __name__ == "__main__":
    main()
