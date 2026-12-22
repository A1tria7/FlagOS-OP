# 多平台合并流程（MERGE）— efficient_attention

首平台 ascend910（issue #73 收尾适配）。后续平台接入按七步：
黄金复用（CPU fp64 参考）→ kernel 本体（`kernel/<platform>.py` 四件套）→
`kernel/platform.py` facade 扩表 → register `_backend_for` 扩键 →
_profile 探测链 → 三层验证 → 文档/catalog 同步。边界（packed/window/
dropout/SQ≠SK bottom-right）按平台如实登记，不互相推广。
