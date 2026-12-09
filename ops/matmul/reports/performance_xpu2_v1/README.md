# Matmul 历史性能归档（P800 XPU 2 / Gems 4.2）

日期为 2026-10-14。物理 XPU 2，`CUDA_VISIBLE_DEVICES=1,2`，逻辑
`cuda:1`，`XMLIR_MATMUL_FAST_MODE=0`。工作树含本地修改，源码身份由
实测快照的 SHA256 核对。原始 Git 字段见归档数据。 [采集环境与指纹](provenance.json)

## 采集与原始判定

12 个非空形状 × 3 dtype，分别测 Native/Triton 的前向和反向。每条独立进程，
预热 20 次、采样 100 次取均值。反向计时同时计算并读回 dA、dB。Native
复用前向图，Triton 直调数学反向，两者均包含完整调用及读取结果的耗时。

两轮各有 144 条记录。完整复验结论为 **136 OK / 4 WARN / 4 FAIL**，
超阈值的 8 项均为 Native。Triton 72 项均为 OK，历史门禁未通过，验收状态为 `PARTIAL`。
[输入与种子](workloads.json) · [基线](baseline.json) · [独立复验](verification.json) · [原始判定](gate.md)

基线轮的 36 行配对表保留原有自研/原生耗时比。三种 dtype 的分发样本分别
留档。 [历史配对表](results.md) · [FP32 分发](dispatch_xpu2_float32_63x127x65.json) · [FP16 分发](dispatch_xpu2_float16_63x127x65.json) · [BF16 分发](dispatch_xpu2_bfloat16_63x127x65.json)

<a id="native-anomalies"></a>
## 八项 Native 异常的追加复核

8 个超阈值用例各追加 3 次独立进程测量，沿用同一容器、设备、输入和
采样次数。表中单位为 ms，变化率相对本次历史基线。

| 用例 | 基线 ms | 完整复测 ms | 复测变化 | 重复 1/2/3 ms | 重复均值 | 均值相对基线 |
|---|---:|---:|---:|---:|---:|---:|
| large_input.float32.backward | 0.193877 | 0.246784 | +27.3% | 0.160156 / 0.209400 / 0.157595 | 0.175717 | -9.4% |
| matrix_regular.float16.forward | 0.041121 | 0.056796 | +38.1% | 0.043609 / 0.041975 / 0.041821 | 0.042468 | +3.3% |
| matrix_vector.float32.backward | 0.150817 | 0.221842 | +47.1% | 0.150516 / 0.149866 / 0.195607 | 0.165330 | +9.6% |
| noncontiguous.bfloat16.backward | 0.195719 | 0.266999 | +36.4% | 0.227798 / 0.172199 / 0.205451 | 0.201816 | +3.1% |
| noncontiguous.float16.backward | 0.165623 | 0.234561 | +41.6% | 0.163671 / 0.271824 / 0.208265 | 0.214587 | +29.6% |
| vector_matrix.bfloat16.backward | 0.167057 | 0.210679 | +26.1% | 0.164038 / 0.245441 / 0.208107 | 0.205862 | +23.2% |
| vector_matrix.float16.backward | 0.204462 | 0.251251 | +22.9% | 0.156103 / 0.249888 / 0.203790 | 0.203260 | -0.6% |
| zero_input.bfloat16.backward | 0.178073 | 0.228168 | +28.1% | 0.200195 / 0.213490 / 0.249934 | 0.221206 | +24.2% |

其中 4 项的重复均值落在基线 ±10% 内，另外 4 项仍慢约 23% 至 30%。
保留完整轮的原判定。Gems 5 的对比及最终中央门禁见 [追加复核原始记录](anomaly_repeats.json) · [当前性能分册](../performance.md)
