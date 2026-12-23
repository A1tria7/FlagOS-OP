# Biren166M 逐项延迟与复测

单位为 ms，括号内相对原基线的变化率与原始判定。完整 ID 在首列前加 `ops.matmul.`。空格用短横线表示该轮未选该项。

| 用例 | 11 月基线 | 初测 01 | 复测 02 | 优化后 03 | 定向 04 | 定向 05 | 定向 06 |
|---|---:|---|---|---|---|---|---|
| batch_broadcast.bfloat16.backward.torch | 5.005817 | 5.153246 (+2.9% OK) | - | 4.818543 (-3.7% OK) | - | - | - |
| batch_broadcast.bfloat16.forward.torch | 2.41952 | 2.417401 (-0.1% OK) | - | 2.391397 (-1.2% OK) | - | - | - |
| batch_broadcast.float32.backward.torch | 5.471022 | 5.334062 (-2.5% OK) | - | 5.275794 (-3.6% OK) | - | - | - |
| batch_broadcast.float32.forward.torch | 2.690294 | 2.660049 (-1.1% OK) | - | 2.581269 (-4.1% OK) | - | - | - |
| batch_tail.bfloat16.backward.torch | 1.823062 | 2.040420 (+11.9% OK) | - | 2.006681 (+10.1% OK) | - | - | - |
| batch_tail.bfloat16.forward.torch | 0.853037 | 0.948108 (+11.1% OK) | - | 0.966417 (+13.3% OK) | - | - | - |
| batch_tail.float32.backward.torch | 1.887508 | 2.143841 (+13.6% OK) | - | 2.412046 (+27.8% WARN) | 2.134175 (+13.1% OK) | 2.092888 (+10.9% OK) | 2.124318 (+12.5% OK) |
| batch_tail.float32.forward.torch | 0.89706 | 1.024760 (+14.2% OK) | - | 1.015368 (+13.2% OK) | - | - | - |
| dot.bfloat16.backward.torch | 0.730024 | 0.764200 (+4.7% OK) | - | 0.736973 (+1.0% OK) | - | - | - |
| dot.bfloat16.forward.torch | 0.282562 | 0.308400 (+9.1% OK) | - | 0.261709 (-7.4% OK) | - | - | - |
| dot.float32.backward.torch | 0.728854 | 0.791395 (+8.6% OK) | - | 0.680414 (-6.6% OK) | - | - | - |
| dot.float32.forward.torch | 0.298174 | 0.321543 (+7.8% OK) | - | 0.275687 (-7.5% OK) | - | - | - |
| large_input.bfloat16.backward.torch | 0.772219 | 0.995468 (+28.9% WARN) | 0.956269 (+23.8% WARN) | 0.825589 (+6.9% OK) | - | - | - |
| large_input.bfloat16.forward.torch | 0.348148 | 0.370485 (+6.4% OK) | - | 0.320291 (-8.0% OK) | - | - | - |
| large_input.float32.backward.torch | 0.803199 | 1.053110 (+31.1% FAIL) | 0.978701 (+21.9% WARN) | 0.851193 (+6.0% OK) | - | - | - |
| large_input.float32.forward.torch | 0.423746 | 0.388797 (-8.2% OK) | - | 0.331768 (-21.7% OK) | - | - | - |
| matrix_regular.bfloat16.backward.torch | 0.789681 | 0.987413 (+25.0% WARN) | 0.964764 (+22.2% WARN) | 0.857503 (+8.6% OK) | - | - | - |
| matrix_regular.bfloat16.forward.torch | 0.352335 | 0.442933 (+25.7% WARN) | 0.384186 (+9.0% OK) | 0.322569 (-8.4% OK) | - | - | - |
| matrix_regular.float32.backward.torch | 0.781578 | 0.984296 (+25.9% WARN) | 0.982069 (+25.7% WARN) | 0.874641 (+11.9% OK) | - | - | - |
| matrix_regular.float32.forward.torch | 0.351828 | 0.378912 (+7.7% OK) | - | 0.327593 (-6.9% OK) | - | - | - |
| matrix_tail.bfloat16.backward.torch | 0.776697 | 0.952669 (+22.7% WARN) | 0.956069 (+23.1% WARN) | 0.856176 (+10.2% OK) | - | - | - |
| matrix_tail.bfloat16.forward.torch | 0.350321 | 0.376490 (+7.5% OK) | - | 0.323971 (-7.5% OK) | - | - | - |
| matrix_tail.float32.backward.torch | 0.808831 | 0.983903 (+21.6% WARN) | 0.982450 (+21.5% WARN) | 0.857810 (+6.1% OK) | - | - | - |
| matrix_tail.float32.forward.torch | 0.360086 | 0.391122 (+8.6% OK) | - | 0.334009 (-7.2% OK) | - | - | - |
| matrix_tiny.bfloat16.backward.torch | 0.746629 | 0.951409 (+27.4% WARN) | 0.962368 (+28.9% WARN) | 0.827323 (+10.8% OK) | - | - | - |
| matrix_tiny.bfloat16.forward.torch | 0.343005 | 0.370328 (+8.0% OK) | - | 0.315708 (-8.0% OK) | - | - | - |
| matrix_tiny.float32.backward.torch | 0.799858 | 0.987550 (+23.5% WARN) | 0.966724 (+20.9% WARN) | 0.844181 (+5.5% OK) | - | - | - |
| matrix_tiny.float32.forward.torch | 0.360741 | 0.385773 (+6.9% OK) | - | 0.332496 (-7.8% OK) | - | - | - |
| matrix_vector.bfloat16.backward.torch | 0.746896 | 0.868504 (+16.3% OK) | - | 0.747434 (+0.1% OK) | - | - | - |
| matrix_vector.bfloat16.forward.torch | 0.388789 | 0.379422 (-2.4% OK) | - | 0.321810 (-17.2% OK) | - | - | - |
| matrix_vector.float32.backward.torch | 0.817223 | 0.899948 (+10.1% OK) | - | 0.776458 (-5.0% OK) | - | - | - |
| matrix_vector.float32.forward.torch | 0.364731 | 0.487923 (+33.8% FAIL) | 0.394417 (+8.1% OK) | 0.338736 (-7.1% OK) | - | - | - |
| noncontiguous.bfloat16.backward.torch | 0.732984 | 0.862189 (+17.6% OK) | - | 0.736370 (+0.5% OK) | - | - | - |
| noncontiguous.bfloat16.forward.torch | 0.385641 | 0.484138 (+25.5% WARN) | 0.471904 (+22.4% WARN) | 0.412196 (+6.9% OK) | - | - | - |
| noncontiguous.float32.backward.torch | 0.756165 | 0.909968 (+20.3% WARN) | 0.889477 (+17.6% OK) | 0.762751 (+0.9% OK) | - | - | - |
| noncontiguous.float32.forward.torch | 0.399256 | 0.489452 (+22.6% WARN) | 0.568523 (+42.4% FAIL) | 0.415419 (+4.0% OK) | - | - | - |
| rank_one.bfloat16.backward.torch | 0.682874 | 0.753544 (+10.3% OK) | - | 0.645628 (-5.5% OK) | - | - | - |
| rank_one.bfloat16.forward.torch | 0.346027 | 0.371437 (+7.3% OK) | - | 0.320046 (-7.5% OK) | - | - | - |
| rank_one.float32.backward.torch | 0.715301 | 0.770834 (+7.8% OK) | - | 0.668851 (-6.5% OK) | - | - | - |
| rank_one.float32.forward.torch | 0.362892 | 0.388557 (+7.1% OK) | - | 0.334331 (-7.9% OK) | - | - | - |
| vector_matrix.bfloat16.backward.torch | 0.739557 | 0.867258 (+17.3% OK) | - | 0.733386 (-0.8% OK) | - | - | - |
| vector_matrix.bfloat16.forward.torch | 0.349351 | 0.376933 (+7.9% OK) | - | 0.322282 (-7.7% OK) | - | - | - |
| vector_matrix.float32.backward.torch | 0.759211 | 0.881698 (+16.1% OK) | - | 0.765175 (+0.8% OK) | - | - | - |
| vector_matrix.float32.forward.torch | 0.369441 | 0.393347 (+6.5% OK) | - | 0.335862 (-9.1% OK) | - | - | - |
| zero_input.bfloat16.backward.torch | 0.772162 | 0.960205 (+24.4% WARN) | 0.964251 (+24.9% WARN) | 0.820954 (+6.3% OK) | - | - | - |
| zero_input.bfloat16.forward.torch | 0.344657 | 0.371129 (+7.7% OK) | - | 0.317185 (-8.0% OK) | - | - | - |
| zero_input.float32.backward.torch | 0.795608 | 0.988847 (+24.3% WARN) | 1.059376 (+33.2% FAIL) | 0.849575 (+6.8% OK) | 0.843698 (+6.0% OK) | 0.845804 (+6.3% OK) | 0.847186 (+6.5% OK) |
| zero_input.float32.forward.torch | 0.361768 | 0.396258 (+9.5% OK) | - | 0.333936 (-7.7% OK) | - | - | - |
