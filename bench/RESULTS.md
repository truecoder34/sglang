cpu: machine=? model=? cpu_part=0xd49 i8mm=True
threads: 4

## Dense int8 scaled mm (bf16 activations)

| M | N | K | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|
| 1 | 2048 | 2048 | 0.047 | 0.039 | 180.2 | 217.3 | 1.21x |
| 8 | 2048 | 2048 | 0.124 | 0.104 | 541.8 | 642.2 | 1.19x |
| 64 | 2048 | 2048 | 0.672 | 0.523 | 798.5 | 1026.5 | 1.29x |

## MoE fused_experts int8

| M | N | K | E | topk | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 2048 | 2048 | 8 | 4 | 9.397 | 7.716 | 685.6 | 835.0 | 1.22x |
