cpu: machine=? model=? cpu_part=0xd49 i8mm=True
threads: 4

## Dense int8 scaled mm (bf16 activations)

| M | N | K | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|
| 1 | 2048 | 2048 | 0.048 | 0.041 | 175.8 | 203.0 | 1.15x |
| 8 | 2048 | 2048 | 0.124 | 0.105 | 540.7 | 641.6 | 1.19x |
| 64 | 2048 | 2048 | 0.677 | 0.527 | 792.9 | 1018.4 | 1.28x |

## MoE fused_experts int8

| M | N | K | E | topk | raw ms | packed ms | raw GFLOPS | packed GFLOPS | speedup |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 2048 | 2048 | 8 | 4 | 9.294 | 7.620 | 693.2 | 845.4 | 1.22x |
