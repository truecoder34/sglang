cpu: machine=? model=? cpu_part=0xd49 i8mm=True
threads: 4

## Dense int8 scaled mm (bf16 activations)

| M | N | K | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|
| 1 | 2048 | 2048 | 0.047 | 0.041 | 178.3 | 205.9 | 1.15x |
| 8 | 2048 | 2048 | 0.124 | 0.099 | 542.1 | 679.6 | 1.25x |
| 64 | 2048 | 2048 | 0.678 | 0.522 | 791.9 | 1028.0 | 1.30x |

## MoE fused_experts int8

| M | N | K | E | topk | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 2048 | 2048 | 8 | 4 | 9.676 | 7.988 | 665.8 | 806.5 | 1.21x |
