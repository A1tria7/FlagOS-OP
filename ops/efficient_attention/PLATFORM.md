# 平台绑定清单（Platform Binding）— efficient_attention

## Ascend 910（issue #73 收尾适配, 2026-12-10）

| 绑定项 | 结论 |
|---|---|
| 注册 key | 双键 `AutogradPrivateUse1` + `PrivateUse1`（grad/no_grad + inference_mode） |
| 底层 | FlagGems `_scaled_dot_product_efficient_attention`（**函数直调**，不依赖 flag_gems.enable()；BHSD 契约） |
| 布局 | 低层入口对外 **BSHD**（与 PyTorch CUDA 低层契约一致）；内部转 BHSD；LSE 返回 **(B,H,S) fp32**（不做 BSHD 转置） |
| max_seqlen | 稠密输入返回 (S, S)（PyTorch 契约：未 packed 时为各自实际序列长） |
| 边界 | dropout>0 / cu_seqlens / seqlen_k / window_size / SQ≠SK bottom-right → `NotImplementedError`；SQ==SK 时 custom_mask_type 1/2 等价 |
| 反向 | autograd.Function + FlagGems efficient backward（BHSD，grad_input_mask 按需） |
| head_dim | < 16 时零填充到 16 后送入底层，输出与梯度切回原宽度；缺省 scale 按原始 head_dim 显式下传（FlagGems `_attn_fwd` 的 head 块取 next_power_of_2(head_dim)，head_dim ≤ 8 时编译期断言失败；issue #86） |
