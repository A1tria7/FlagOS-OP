# attention 数值判定负例回归（issue #73 复审边界）：
# 四返回值与 output/LSE 数值必须都存在，缺 LSE 不得放行。
from probes.ascend910_attention_probe import _numerical


def _entry(**over):
    e = {
        "n_returns": 4,
        "returns": [{"shape": [2, 4, 8, 8]}, {"shape": [2, 4, 8]},
                    {"shape": []}, {"shape": []}],
        "out_dtype": "torch.float16",
        "lse_dtype": "torch.float32",
        "out_rel_all": [1e-4],
        "lse_rel_all": [1e-7],
    }
    e.update(over)
    return e


def test_numerical_pass_requires_all_fields():
    assert _numerical(_entry())["numerical_pass"] is True
    # 缺 LSE 数值
    e = _entry(lse_rel_all=None)
    e.pop("lse_rel_all")
    e.pop("lse_vs_ref_natural_log", None)
    r = _numerical(e)
    assert r["numerical_pass"] is False and "lse" in r["error"]
    # 缺四返回值
    assert _numerical(_entry(n_returns=3))["numerical_pass"] is False
    # 缺 dtype
    assert _numerical(_entry(lse_dtype=None))["numerical_pass"] is False
    # 空/None 数值
    assert _numerical(_entry(out_rel_all=[]))["numerical_pass"] is False
    assert _numerical(_entry(out_rel_all=[None]))["numerical_pass"] is False


def test_numerical_rejects_over_tolerance():
    assert _numerical(_entry(out_rel_all=[0.06]))["numerical_pass"] is False
    assert _numerical(_entry(lse_rel_all=[0.06]))["numerical_pass"] is False
