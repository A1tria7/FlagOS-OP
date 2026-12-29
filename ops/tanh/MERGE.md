# tanh 多平台合并流程

1. 复用 `goldendata/` 的 CPU 权威数据，先跑 native 与候选黄金；
2. 新平台只新增独立 backend，禁止在 P800 backend 中堆平台分支；
3. 明确设备类型、canonical/compatibility dispatch key 和 autograd 入口；
4. 为平台新增 profile 或局部 profile 适配，禁止硬编码共享服务器卡号；
5. 跑 kernel/op/framework 三层，framework 必须有调用计数和基线双跑；
6. 跑全部 shape×dtype 前反向性能矩阵，报告 native 对照和应用范围；
7. 更新 README、REPORT、PLATFORM、reports、catalog、性能注册表和索引。

冲突处理采用“平台文件并列、公共语义复用”的原则；不得用新平台实现覆盖
已有平台证据。每个平台的证据等级独立登记。
