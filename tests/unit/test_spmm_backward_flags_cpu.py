# 反向梯度标志透传回归（issue #74 复审第 2 点）。
import inspect

from ops.spmm.kernel import platform as P


class _Stub:
    calls = []

    @staticmethod
    def spmm_backward(csr, dense, grad_out, need_vals=True, need_dense=True):
        _Stub.calls.append((need_vals, need_dense))
        return ("dv" if need_vals else None, "db" if need_dense else None)


def test_backward_flags_reach_backend():
    _Stub.calls.clear()
    assert P.spmm_backward(_Stub, "c", "d", "g",
                           need_vals=False, need_dense=True) == (None, "db")
    assert P.spmm_backward(_Stub, "c", "d", "g",
                           need_vals=True, need_dense=False) == ("dv", None)
    assert P.spmm_backward(_Stub, "c", "d", "g") == ("dv", "db")
    assert _Stub.calls == [(False, True), (True, False), (True, True)]


class _OldBackend:
    @staticmethod
    def spmm_backward(csr, dense, grad_out):
        return ("dv", "db")


def test_old_backend_without_flags_still_supported():
    # thead/p800 后端没有 need_* 参数时不应 TypeError
    assert P.spmm_backward(_OldBackend, 1, 2, 3,
                           need_vals=False, need_dense=False) == ("dv", "db")
