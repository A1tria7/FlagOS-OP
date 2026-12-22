"""efficient_attention（aten::_efficient_attention_forward 六返回值）包态入口。"""
from .kernel.ascend910 import efficient_attention_forward  # noqa: F401
from .register import register_a1  # noqa: F401
