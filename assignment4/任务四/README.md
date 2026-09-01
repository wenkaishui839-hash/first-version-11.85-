# 任务四: C 语言 / Spike 端到端推理与 RVV 跑分

目标: 用纯 C 手写 `PaddedBlockCirculantNICE` 的**生成方向前向推理**（Z → X），
在 Spike 模拟器上运行并统计 RVV 指令占比。

## 任务分解（全部完成）

| 步骤 | 内容 | 状态 |
|------|------|------|
| 1 | 权重读取（`fopen`/`fread` 二进制） | ✅ `load_weights.c` + `convert_weights.py` |
| 2 | 手写前向推理主逻辑（切分、Circulant 算子、ReLU、ScalingLayer、裁剪） | ✅ `inference.c`（与 PyTorch 比对通过） |
| 3 | Spike 仿真跑分 + RVV 指令统计 | ✅ `circulant_rvv.c` + 任务一 RVV 算子 |

## 文件结构

| 文件 | 作用 |
|------|------|
| `convert_weights.py` | 把任务三导出的文本权重 `.txt` 转成二进制 `.bin`（只跑一次） |
| `load_weights.h/.c` | 第一步: `fopen`/`fread` 读取两个 `.bin` 到 C 内存 |
| `circulant_op.h` | 循环卷积算子统一接口（`circulant_op_init` / `circulant_op_f32`） |
| `circulant_scalar.c` | 标量 FFT 算子（主机 x86 校验用） |
| `circulant_rvv.c` | RVV 算子封装（Spike 跑分用，链接任务一算子） |
| `inference.h/.c` | 第二步: NICE 生成方向前向推理主逻辑 |
| `main.c` | 第一步自检程序（`load_weights_test`） |
| `infer_main.c` | 第二步推理入口（结果写 stdout） |
| `gen_reference.py` | 生成固定 Z + PyTorch 参考输出（虚拟机 torch 环境跑） |
| `compare.py` | 比对 C 输出与 PyTorch 参考（纯 Python） |
| `Makefile` | 编译 / 运行脚本 |

RVV 版额外链接任务一的 7 个算子源文件（`../dachuang/` 下）:
`irdfft_butterfly_compute.c`、`irdfft_external.c`、`irdfft_half_complex_mul.c`、
`irdfft_circulant.c`、`rdfft_butterfly_compute.c`、`external.c`、`twiddle_factors.c`。

## 运行流程

```bash
cd ~/桌面/dachuang/任务四

make convert        # ① 一次性: 文本权重 .txt -> 二进制 .bin
make run-load       # ② 第一步自检
make run-infer      # ③ 第二步: 标量推理 (x86), 输出 x_out.txt
python3 compare.py  # ④ 比对标量推理结果
make run-infer-rvv  # ⑤ 第三步: RVV 推理 (Spike), 输出 x_out_rvv.txt
python3 compare.py x_out_rvv.txt   # ⑥ 比对 RVV 推理结果
```

## 验证结果

### 第一步: 权重读取

`make run-load` 预期输出:

```
block-circulant 层数 : 24
总参数量            : 105472 (期望 105472)
权重数值和 (校验用) : 1880.16069
[自检通过] 层数与参数量与 PaddedBlockCirculantNICE 一致。
```

### 第二步: 正确性比对

`python3 compare.py x_out_rvv.txt` 实测: `最大绝对误差 1.19e-06`、`RMSE 2.01e-07`、
`结论: 通过`。这说明 NICE 切分 / 层序 / reverse 标志 / ScalingLayer / 裁剪全部正确，
且 RVV 推理与 PyTorch 参考在 float32 舍入量级内一致。

### 第三步: RVV 指令统计

| 指标 | 优化前（文本加载） | 优化后（二进制加载） |
|------|-------------------|---------------------|
| 总指令数 | 79,330,206 | 28,548,887 |
| RVV 向量指令数 | 3,572,712 | 3,376,156 |
| 向量化率 | 4.50% | **11.83%** |

> RVV 版最终保留的优化是**二进制权重加载**（`load_weights.c` 由文本 `strtod`
> 改为二进制 `fread`），总指令数下降约 64%，向量化率从 4.50% 提升到 11.83%。
> 曾尝试的「位反转向量化」（`external.c` / `irdfft_external.c` 用 `vluxei32` gather）
> 在 GCC 15.1.0 / Spike 上产生 NaN（每个 256 块前 64 个元素出错），已回退为标量 swap，未保留。

## 最终效果

**① `make run-load` 输出（关键行）：**

```
block-circulant 层数 : 24
ScalingLayer 特征数  : 1024
总参数量            : 105472 (期望 105472)
权重数值和 (校验用) : 1880.16069
[自检通过] 层数与参数量与 PaddedBlockCirculantNICE 一致。
```

**② `python3 compare.py x_out_rvv.txt` 输出：**

```
维度: 784
最大绝对误差: 1.192000e-06  (下标 329, C=0.980170846, PyTorch=0.980172038)
均方根误差(RMSE): 2.014592e-07
结论: 通过 —— 误差在 float32 舍入量级, C 推理与 PyTorch 一致
```

**③ RVV 指令统计（`spike -l` 日志）：**

```
总指令数       : 28,548,887
RVV 向量指令数 : 3,376,156
向量化率       : 11.83%
```
