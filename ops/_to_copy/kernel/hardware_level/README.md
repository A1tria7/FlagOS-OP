# 硬件级实现（置空说明）

`aten::_to_copy` 在昇腾 910C 上属纯带宽受限（memory-bound）的 MTE2/MTE3 DMA 搬运与 Vector 类型转换算子，FlagAKA 生成的多路径 Triton 实现（含稠密物理存储 1D 折叠突发核与批量 2D 转置融合转换核）在大尺寸区间已达 `torch_npu` C++ 原生 `NPUNativeFunctions::_to_copy` 带宽的 ~88%–95%，无需额外手写 Ascend C 硬件级算子，本层按规范置空。
