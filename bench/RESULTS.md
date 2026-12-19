cpu: machine=? model=? cpu_part=0xd49 i8mm=True
threads: 4

## Dense int8 scaled mm (bf16 activations)

| M | N | K | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|
| 1 | 2048 | 2048 | 0.046 | 0.041 | 184.0 | 205.4 | 1.12x |
| 8 | 2048 | 2048 | 0.122 | 0.098 | 552.1 | 681.6 | 1.23x |
| 64 | 2048 | 2048 | 0.677 | 0.523 | 793.4 | 1026.3 | 1.29x |

## MoE fused_experts int8

| M | N | K | E | topk | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 2048 | 2048 | 8 | 4 | 9.713 | 8.078 | 663.3 | 797.5 | 1.20x |
