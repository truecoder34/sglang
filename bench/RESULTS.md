cpu: machine=? model=? cpu_part=0xd49 i8mm=True
threads: 4

## Dense int8 scaled mm (bf16 activations)

| M | N | K | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|
| 1 | 2048 | 2048 | 0.048 | 0.043 | 173.1 | 197.2 | 1.14x |
| 8 | 2048 | 2048 | 0.126 | 0.105 | 532.8 | 638.2 | 1.20x |
| 64 | 2048 | 2048 | 0.678 | 0.531 | 792.3 | 1010.8 | 1.28x |

## MoE fused_experts int8

| M | N | K | E | topk | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 2048 | 2048 | 8 | 4 | 9.249 | 7.812 | 696.5 | 824.7 | 1.18x |
