# 两项平台侧修复的真机验证

对应[回传评论](https://github.com/FLAG-OP/FlagOS-OP/issues/88#issuecomment-7870113745)的发现 5、6 和修复 PR [#96](https://github.com/FLAG-OP/FlagOS-OP/pull/96)、[#97](https://github.com/FLAG-OP/FlagOS-OP/pull/97)。这不是交接包步骤，也不改变正式运行的结论；用来确认两项修复各自消除了对应的失败。

| 目录 | 源码 | 结果 |
|---|---|---|
| `spmm-fix-only/` | 固定提交 `58a5d02` + #96（spmm framework 子进程沿用父进程设备） | 27 条：25 passed、2 failed；spmm framework 转为 passed |
| `both-fixes/` | 固定提交 `58a5d02` + #96 + #97（P800 layer_norm / native_layer_norm 形状契约） | 27 条：27 passed，`errors=[]` |

对照：未打补丁的正式运行是 24 passed、3 failed（`../source/`）；只导出 `SPMM_TEST_DEVICE=cuda:0` 的复测是 25 passed、2 failed（`../retest-source-spmm-device/`）。

```bash
# 在对应源码根目录；逻辑 cuda:0 = 物理 XPU2（CUDA_VISIBLE_DEVICES=2），未设置 SPMM_TEST_DEVICE
CUDA_VISIBLE_DEVICES=2 FLAGOS_OP_DISABLE=1 python3 scripts/check_platform_source.py \
  --family kunlunxin --profile p800-kunlunxin-gems5 --device 0 --run \
  --output p800-kunlunxin-gems5-source.json
```

每个目录含主 JSON 与 27 个选中 case 的 `*-source-case-NNN.json`；另外 48 条属 `p800-kunlunxin`，`not_selected`。
