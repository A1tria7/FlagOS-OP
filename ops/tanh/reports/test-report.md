# tanh 测试报告（P800，2026-12-23）

| 层级 | 覆盖 | 结果 |
|---|---|---|
| CPU 契约 | reference、特殊值、注册源码、小边界与 backend 守卫契约 | 5/5 PASS |
| 全库 CPU 单测 | `pytest -q tests/unit` | 522 PASS |
| 烟测 | 17/255/257 × fp16/bf16/fp32，前向+反向 | 9/9 PASS，前向最大误差 1.79e-7、反向 0 |
| kernel | 19 shape、三 dtype、布局、空/标量、特殊值、反向、哨兵 | 75 forward + 9 backward PASS，最大误差 2.44e-4 |
| op | 双键注册、前反向、回退 dtype、计数 | PASS，命中 20 |
| 默认路径 | native 前向 redispatch + 自建 autograd 反向 | 4097/fp32 前反向最大误差 0 |
| framework | RNN 状态更新，三 dtype，基线/注入子进程双跑 | C1 PASS，命中 3 |
| 黄金 | 57 项 CPU 权威黄金 | candidate 57/57；native 54/57（`-0.0` signbit） |
| 性能 | 21 shape×dtype，前反向共 42 组 | candidate 0 组胜出；默认保持 native |
| 包化 | `import ops.tanh` + 性能 provider 发现 | PASS |

测试环境：昆仑芯 P800 OAM；宿主物理 XPU2 映射为容器逻辑 XPU0；
PyTorch 2.9.0+cu129、Triton 3.0.0、FlagGems 5.0.0、XPU-RT 5.0.21。

应用 shape 包括 `(2,64,4096)`；尾块包括 17、255、257、4097、65535、
65537；布局包括转置、切片和 expand。特殊值包括 `±0、±20、±100、±inf、nan`。

早期单独 framework 复测中一次 baseline 子进程退出时打印非致命
`cuapiMemFree status=4`；最终一键回归未再出现，退出码为 0，三 dtype 均
通过，容器自动删除。该信息仅作为运行时噪声记录。

全库 `python3 ops/test_packaging.py` 在当前昆仑芯镜像的脚本第 10 行因缺少
`torch_npu` 退出，发生在算子扫描之前；Tanh 包化直导入和
`common.perf_registry` provider 发现已单独通过。完整全库包化需在 CI 或
含 torch_npu 的对应环境执行。
