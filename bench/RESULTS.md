cpu: machine=? model=? cpu_part=0xd49 i8mm=True
threads: 4

## Dense int8 scaled mm (bf16 activations)

| M | N | K | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|
| 1 | 2048 | 2048 | 0.047 | 0.040 | 177.0 | 210.0 | 1.19x |
| 8 | 2048 | 2048 | 0.125 | 0.100 | 535.0 | 670.5 | 1.25x |
| 64 | 2048 | 2048 | 0.683 | 0.525 | 785.6 | 1021.8 | 1.30x |

## MoE fused_experts int8

| M | N | K | E | topk | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 2048 | 2048 | 8 | 4 | 9.790 | 8.279 | 658.1 | 778.2 | 1.18x |
