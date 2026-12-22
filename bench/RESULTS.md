cpu: machine=? model=? cpu_part=0xd49 i8mm=True
threads: 4

## Dense int8 scaled mm (bf16 activations)

| M | N | K | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|
| 1 | 2048 | 2048 | 0.047 | 0.039 | 180.4 | 215.2 | 1.19x |
| 8 | 2048 | 2048 | 0.126 | 0.101 | 534.1 | 663.4 | 1.24x |
| 64 | 2048 | 2048 | 0.677 | 0.530 | 793.3 | 1013.9 | 1.28x |

## MoE fused_experts int8

| M | N | K | E | topk | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 2048 | 2048 | 8 | 4 | 10.024 | 8.213 | 642.7 | 784.4 | 1.22x |
