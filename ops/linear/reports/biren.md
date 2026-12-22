# linear（aten::linear）：Biren166M 平台报告

状态：**C1 PASS（FP32/BF16）；真实 vLLM C2 未做**

## 1. 环境

| 项 | 实际值 |
|---|---|
| 日期 | 2026-12-22 |
| 容器 | `tyanfeng-matmul-biren-c1-card3` |
| profile / 设备 | `biren` / `supa:0` |
| Python / torch | 3.10.12 / 2.8.0+cpu |
| torch_br | 1.11.0.20800+br1xx |
| Triton / FlagGems | 未安装 |

## 2. 实现与边界

- 文件：`ops/linear/kernel/biren.py`
- 注册：`AutogradPrivateUse1` + `PrivateUse1` 双键。
- 路径：SUPA 二维矩阵乘与 bias 加法组合。
- 反向：Biren 专用二维矩阵乘计算输入、权重和 bias 梯度。
- dtype：FP32 / BF16；BR10x 明确不支持 FP16。
- 厂商限制：单个矩阵乘调用的某一维不能超过 8192（SUBLAS
  `reshaped batch_count over 1024`）。后端按 8192 分块后，`N=11008`
  的精度基础与性能用例均通过。

## 3. 真机正确性

统一黄金：

```text
[linear:native@supa:0] 97/97 PASS, worst_rel=8.403e-03
```

完整黄金共 146 条，其中 FP16 自动跳过；支持的 FP32/BF16 共 97 条全部通过。

## 4. 三层测试

| 层 | 结果 |
|---|---|
| kernel | PASS；最大相对误差 `8.065e-3`，确定性/输入敏感哨兵通过 |
| op | PASS；拦截 7 次，`F.linear` 命中，`inference_mode` 命中 1 次，CPU 隔离通过 |
| framework | PASS；mini FFN 两次 matmul，BF16 输出、续写和梯度相对误差均为 0，共命中 16 次 |

复跑命令：

```bash
python ops/linear/example.py biren
python ops/linear/script/check_accuracy.py --profile biren --impl native
```

## 5. 性能

短采样（20 次预热、100 次采样、前后同步；共享卡，只作回归记录，不作优化收益结论）：

| M×K×N | dtype | 自研后端 ms | torch 组合 ms | TFLOPS（自研） |
|---|---|---:|---:|---:|
| 4096×4096×4096 | FP32 | 5.0196 | 7.0677 | 27.38 |
| 4096×4096×4096 | BF16 | 2.5313 | 4.1460 | 54.30 |
| 8192×8192×8192 | FP32 | 27.4371 | 40.9295 | 40.07 |
| 8192×8192×8192 | BF16 | 11.6011 | 23.6048 | 94.78 |
| 4096×11008×11008 | FP32 | 48.5322 | 33.6497 | 20.45 |
| 4096×11008×11008 | BF16 | 36.9007 | 31.3977 | 26.90 |
| 1×4096×4096 | FP32 | 4.0473 | 4.1350 | 0.01 |
| 1×4096×4096 | BF16 | 2.1224 | 2.1943 | 0.02 |

`N=11008` 使用 8192 分块；未做 profiler 分解，不将该结果写成优化结论。

## 6. 原始证据

- [perf_linear_biren.json](perf_linear_biren.json)
- [biren_example.log](biren_evidence/biren_example.log)
- [biren_accuracy.log](biren_evidence/biren_accuracy.log)
- [biren_perf.log](biren_evidence/biren_perf.log)
- [biren_env.log](biren_evidence/biren_env.log)

当前结论为支持 dtype 的 **C1 PASS**。没有真实 vLLM 引擎消费证据，不登记 C2。
