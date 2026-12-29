# square 反向断链：分组对照、补丁与修复后的小训练步（2026-12-22）

对应 #86 管理方复审第 1、3 项，也是向上游反馈的材料。只记录，不判定。

## 结论

1. **昇腾栈上断链确认。** `flag_gems.enable()` 把 `aten::square` 注册到后端键 `PrivateUse1`。此后 `AutogradPrivateUse1` 上生效的是 torch_npu 为所有算子统一登记的后端回退（`VariableFallbackKernel.cpp:233`），它只透传到后端 kernel、不记录节点。`x.square()` 的 `grad_fn` 变成 `CppFunction`，下游只剩 `AccumulateGrad`，对输入求梯度报“未在图中使用”。
2. **失效面是非原地 `aten::square`。** `square_` 与 `square.out` 另有两处独立偏差，见第 2 节，本次没有修。
3. **修复在本机加载版本的隔离副本和上游 `v5.3.5` 标签源码上都成立**：入口点自己记录节点，并只在本后端的 Autograd 键上登记。官方 wheel 下的原始 CSR + `square().mean()` 小训练步，修复前两路梯度全零，修复后 dvalues 4/4、dRHS 12/12 非零。
4. **只收窄注册集也能恢复梯度**，但在本机会把 `x.square()` 送到 `pow(x, 2)`，前向出现 4.77e-7 的误差；可求导实现保留 Triton 的 `x * x`，前向误差为 0。

## 1. 分组对照

探针 `probes/ascend910_flaggems_square_autograd_groups.py`，输出 `probes/out/ascend910_flaggems_square_autograd_groups_2026-12-22.json`。每组一个新进程，输入 `randn(4, 5)`、种子 7、fp32、`npu:0`。梯度误差指对 `2x/N` 的最大绝对误差。

| 组 | 加载的 FlagGems | `AutogradPrivateUse1` 上的 kernel | `x.square()` 的 `grad_fn` | `d(x.square().mean())/dx` | 消费者 dvalues / dRHS 误差 |
|---|---|---|---|---|---|
| native | 共享，未启用 | ATen CompositeImplicitAutograd | PowBackward0 | 1.5e-8 | 1.96e-10 / 3.45e-10 |
| enable | 共享 5.3.5，`enable()` | torch_npu 后端回退 | CppFunction | 未在图中使用 | 求梯度报错 |
| enable_no_square | 共享，只把 `square` 移出注册集 | ATen CompositeImplicitAutograd | PowBackward0 | 1.5e-8 | 1.96e-10 / 3.45e-10 |
| fix | 加载版本副本 + 补丁，`enable()` | FlagGems，`__init__.py:62` | SquareFunctionBackward | 1.5e-8 | 9.67e-11 / 3.45e-10 |
| fix_include | 同一副本，`use_gems(include=["square"])` | FlagGems，`__init__.py:1303` | SquareFunctionBackward | 1.5e-8 | 9.67e-11 / 3.45e-10 |
| upstream | 上游 v5.3.5 标签，未打补丁 | torch_npu 后端回退 | CppFunction | 未在图中使用 | 求梯度报错 |
| upstream_fix | 上游 v5.3.5 标签 + 补丁 | FlagGems，`__init__.py:62` | SquareFunctionBackward | 1.5e-8 | 9.67e-11 / 3.45e-10 |

- 对照项 `pow(2).mean()`、`(x * x).mean()`、`mean`、`sum` 在全部七组里梯度正常。`x.square()` 的值对 `x * x` 的误差除 enable_no_square 为 4.77e-7 外都是 0。
- CPU 张量的 `square()` 梯度在全部七组里都是 ATen 的结果，误差 1.5e-8。补丁没有波及 CPU。
- 消费者是交接包官方输入上的 index_add 组合。本栈原生 CSR matmul 不可用，这一节只做纯栈归因。

注册键取自 `torch._C._dispatch_dump_table("aten::square")`。原生时 `AutogradPrivateUse1` 与 `PrivateUse1` 都是 `RegisterCompositeImplicitAutograd_0.cpp:8832` 的 math kernel。

## 2. `square_` 与 `square.out` 的独立结果

全量启用下，修复前后这三行相同。按复审意见单列，未修。

| 行为 | 原生 | FlagGems 全量启用 |
|---|---|---|
| `square_` 作用于非叶子，梯度对 `8x/N` 的误差 | 6.0e-8 | **0.92**。autograd 仍把张量当作 `2x`，梯度静默出错 |
| `square_` 作用于需要梯度的叶子 | RuntimeError：a leaf Variable that requires grad is being used in an in-place operation | 不报错，叶子的值被改写 |
| `square.out`，输入需要梯度 | RuntimeError：pow(): functions with out=... arguments don't support automatic differentiation | 不报错，返回没有 `grad_fn` 的张量 |
| `square.out` 的数值，输入不需要梯度 | 误差 0 | 误差 0 |

第一行比断链更值得警惕：训练里对中间激活做原地 square 会得到错的梯度且没有任何提示。上游 FlagGems#12606 已列出 `square_`，`square.out` 的 requires_grad 行为偏差需要单列。

## 3. 修复后单跑：原始 CSR + `square().mean()` 小训练步

驱动 `spmm_csr_fix_check.py`，输出 `spmm_csr_fix_check.json`。pip 参数与交接包相同，官方 wheel（SHA256 `94108610594867d3feb5342589adfaeeb4c793e9e6f39e96cca68920777d5e3d`）装进可丢弃 venv。输入是 `verify_installed.py` 的原始值：crow `[0, 2, 3, 4]`、col `[0, 2, 1, 2]`、values `[0.2, -0.3, 0.4, 0.5]`、RHS 为 `sin(i*.37+.19)*.1`。`torch.sparse.mm(CSR, rhs)` 由 wheel 的 `aten::_sparse_mm` 接管，默认全量 `flag_gems.enable()`。

| | 修复前（共享 FlagGems） | 修复后（打补丁的隔离副本） |
|---|---|---|
| `_sparse_mm` 命中增量 | 1 | 1 |
| 失败 / 回退 | 0 / 0 | 0 / 0 |
| out 最大误差（非零数） | 3.31e-9（12/12） | 3.31e-9（12/12） |
| loss 最大误差 | 4.74e-11 | 4.74e-11 |
| dvalues 最大误差（非零数） | **1.571e-3（0/4）** | **9.67e-11（4/4）** |
| dRHS 最大误差（非零数） | **6.060e-3（0/12）** | **3.45e-10（12/12）** |
| 全部有限 | 是 | 是 |

修复前没有异常，两路梯度是全零的“空梯度”。误差恰等于参考的幅值，与 #87 复审方的离线核对值一致。参考由 CPU float64 给出：loss 9.373297e-4，dvalues 最大 1.571e-3，dRHS 最大 6.060e-3。

卸载后包已移除，`aten::_sparse_mm` 调度表在安装前与卸载后的 SHA256 相同。

## 4. 补丁与加载文件

- `square_autograd.patch`：对本机加载版本的 diff。
- `upstream_v5.3.5_square_autograd.patch`：对上游标签的 diff。两者的 hunk 相同，只有 `__init__.py` 的行号不同。
- `apply_square_fix.py`：把补丁应用到一份隔离副本。它拒绝路径里含 `site-packages` 的树。
- `loaded-files-sha256.json`：两个文件修复前后的 SHA256，以及补丁文件的 SHA256。

| 文件 | 修复前 | 修复后 |
|---|---|---|
| `ops/square.py`，两棵树相同 | `86a5cbf8cd2d117f…` | `eeae8e603510cb01…` |
| `__init__.py`，本机加载版本 | `58ddb23483d0d14c…` | `af67c480ca25794b…` |
| `__init__.py`，上游 v5.3.5（`a7620cc1`） | `a9fa898ee2d1dd4d…` | `37253e87353dc838…` |

隔离副本分别是本机已安装包的 2600 个文件和上游标签 `src/` 的 2610 个文件，修复后各只有这两个文件不同。共享的 site-packages 没有改动，两个关键文件的 SHA256 与修复前一致。

改动本身：

```python
class SquareFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        ctx.save_for_backward(A)
        return square_func(A)

    @staticmethod
    def backward(ctx, grad_output):
        (A,) = ctx.saved_tensors
        return grad_output * 2.0 * A


def square(A):
    if torch.is_grad_enabled() and A.requires_grad:
        return SquareFunction.apply(A)
    return square_func(A)
```

`_FULL_CONFIG` 里的条目从 `("square", square)` 改为 `("square", square, None, ("Autograd" + backend_info.dispatch_key,))`。`square.out` 与 `square_` 的条目不动。

## 5. 为什么用可求导实现，而不是收窄注册集

收窄注册集是 upstream 之外成本最低的做法，enable_no_square 一组证明它能恢复梯度。但在本机，原生分解是 `pow(x, 2)`，会落到 FlagGems 的标量 pow，也就是 CANN libdevice 的 pow。测试输入上 `x.square()` 的值出现 4.77e-7 的误差，而 Triton 的 `x * x` 为 0。昇腾侧另有一条 pow 精度问题的本地修复记录（FlagFix `pow-square-ascend`），本机的 `pow.py` 不含那项特化。所以昇腾上优先保留 `x * x` 并补齐求导。

## 6. 上游跟踪

- FlagGems#12606（2026-12-20，开放）已把 `square` 与 `square_` 列入未修复清单，测试卡包含昇腾。
- 根因描述见 FlagGems#9380；`chunk` 的同机理先例见 FlagGems#7211。
- 修复方向见 FlagGems PR #12604（开放）：新增 `utils/unary_autograd.py`，入口点自己记录节点，并只在本后端的 Autograd 键上登记 fallthrough。本补丁与它的方向一致。该 helper 合入后，`square` 可以改成 `unary_autograd.out_of_place(...)` 两三行的形式，`square_` 用 `in_place`。

## 7. FlagFix 登记

按 FlagFix 的接入指南，修复要以条目形式登记并保持 `deployable: false` 直到审核。本 PR 没有登记。`flagfix-entry-fields.json` 备齐了登记要用的字段：公开基线 `v5.3.5`（`a7620cc191a0b42e040194622c5758b22a7a25dc`）、两个目标文件的前后 SHA256、补丁 SHA256、验证命令和上游链接。

有一处要注意：本机加载版本的 `__init__.py` 与标签不同，以标签为基线的条目在本机上做 `check` 会停在 `__init__.py` 的哈希。

## 8. 过程说明：一次隔离失误

第 3 节的驱动第一次运行时，用 `Path.resolve()` 解析 venv 的 python。venv 的 `bin/python` 是指向系统解释器的符号链接，`resolve()` 跟过去之后 `--prefix` 指向了系统前缀。结果官方 wheel 被装进了**共享的 site-packages**，而不是可丢弃 venv；约 12:34 到 12:36 之间，由同一驱动的卸载步骤移除。这违反了“不修改共享环境”的要求。

之后的核对：

- 系统与 venv 两个解释器下 `importlib.util.find_spec("flagos_op")` 都是 `None`。
- 共享 site-packages 下没有 `flagos_op` 相关条目，12:30 之后没有任何新建或改动的文件；只有目录自身的 mtime 变了。
- `aten::_sparse_mm` 调度表在安装前与卸载后的 SHA256 相同。
- FlagGems 的 `__init__.py` 与 `ops/square.py` 的 SHA256 未变。

驱动已改为向 venv 解释器询问 `sys.prefix`，并在前缀不是 venv 时拒绝安装。归档的 JSON 来自修正后在可丢弃 venv 里的重跑，结果与第一次相同。

## 9. 回退方法

补丁只存在于隔离副本里，删掉副本或去掉指向它的 `sys.path` 项即可。共享环境没有需要回退的内容。

## 10. 文件

- `README.md`：本页。
- `square_autograd.patch`、`upstream_v5.3.5_square_autograd.patch`、`apply_square_fix.py`、`loaded-files-sha256.json`：第 4 节。
- `spmm_csr_fix_check.py`、`spmm_csr_fix_check.json`：第 3 节的驱动与输出。
- `flagfix-entry-fields.json`：第 7 节。
- `upstream-comment-draft.md`：给上游 FlagGems#12606 的跟评草稿，尚未发出。
