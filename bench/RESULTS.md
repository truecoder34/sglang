cpu: machine=? model=? cpu_part=0xd49 i8mm=True
threads: 4

## Dense int8 scaled mm (bf16 activations)

| M | N | K | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|
| 1 | 2048 | 2048 | 0.046 | 0.038 | 181.1 | 220.9 | 1.22x |
| 8 | 2048 | 2048 | 0.125 | 0.100 | 538.0 | 673.6 | 1.25x |
| 64 | 2048 | 2048 | 0.679 | 0.528 | 790.8 | 1017.3 | 1.29x |

## MoE fused_experts int8

| M | N | K | E | topk | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 2048 | 2048 | 8 | 4 | 9.788 | 8.232 | 658.2 | 782.6 | 1.19x |
