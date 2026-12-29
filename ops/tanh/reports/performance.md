# tanh 性能分册

## 方法

`script/bench_perf.py` 对 7 种 shape × 3 dtype 运行前向和反向，共 42 组
候选/native 时延；默认预热 10 次、计时 50 次，每段前后同步。所有结果只
适用于锁定的 P800 FlagGems 5.0 环境。

## 结果

| 指标 | 前向 | 反向 |
|---|---:|---:|
| case 数 | 21 | 21 |
| candidate 胜出 | 0 | 0 |
| candidate/native 几何平均 | 0.1674× | 0.1644× |

最大输入 `(2048,2048)` 上：

| dtype | 前向 candidate/native | 反向 candidate/native |
|---|---:|---:|
| float16 | 0.2609× | 0.2453× |
| bfloat16 | 0.3002× | 0.1601× |
| float32 | 0.2856× | 0.2360× |

小张量启动开销更明显；17～255 元素前向约为 native 的 0.154～0.234×。
因此当前默认注册路径保持 native，`impl="flaggems"` 只用于显式验证与后续
优化。当前原始数据见 `perf_p800_20261223.json`；12 月 19 日结果作为历史
交叉验证保留。
