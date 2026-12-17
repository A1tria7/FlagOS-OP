# efficient_attention（aten::_efficient_attention_forward 六返回值）

六返回值主入口（output / logsumexp / philox_seed / philox_offset /
max_seqlen_batch_q / max_seqlen_batch_k）在 Ascend 910 的 A1 适配：
双键注册（AutogradPrivateUse1 + PrivateUse1），实现为稠密 BSHD 输入
经 FlagGems 四返回值入口组装（不依赖 flag_gems.enable()）。

```bash
cd ops/efficient_attention
python3 test/kernel_level.py ascend910       # 六返回值契约 + fp64 判卷 + 反向
python3 test/op_level.py ascend910           # 双键三口径拦截 + 调度路径
python3 test/framework_level.py ascend910    # mini attention consumer
python3 ../../probes/ascend910_attention_probe.py   # 含 a1_registered 项
python3 script/gen_golden.py                        # fp64 黄金生成（复用 reference.py）
python3 script/check_accuracy.py --device npu:0     # 黄金精度（162/162）
python3 script/bench_perf.py --device npu:0 \
    --json-out reports/perf_efficient_attention_ascend910.json
```

参考与判卷: `reference.py` 为 fp64 CPU 数学参考（BSHD 入参，BHSD 域
计算，含 dq/dk/dv），黄金生成器复用它；语义/边界见
`reports/development.md`。

范围（如实登记）: 稠密 BSHD、dropout_p=0、custom_mask_type 0/1（SQ==SK
时 1/2 等价）、scale 参数生效；packed/varlen、seqlen_k、window、dropout>0、
SQ≠SK bottom-right 显式 `NotImplementedError`。

head_dim: 小于 16 时零填充到 16 再送入 FlagGems，输出与梯度切回原宽度，
缺省 scale 仍按原始 head_dim 计算（issue #86：FlagGems `_attn_fwd` 的 head
块取 next_power_of_2(head_dim)，head_dim ≤ 8 时编译期断言失败）。真机回归见
`test/kernel_level.py` 与 `test/op_level.py`；CPU 回归（FlagGems 替身）见
`tests/unit/test_efficient_attention_small_head_dim_cpu.py`。
