"""Temporary startup hook (issue #88 item 3 verification): installs the CSR constructor
autograd compatibility module right after the candidate's own `flagos_op.runtime` module
is executed (the candidate's bootstrap imports it when flag_gems is first imported, in
every process including spawned children). torch is importable at that moment, and the
candidate's import hook for flag_gems is left untouched."""
import sys


class _Loader:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def create_module(self, spec):
        create = getattr(self.original, "create_module", None)
        return create(spec) if create else None

    def exec_module(self, module):
        self.original.exec_module(module)
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "p800_csr_constructor_autograd_compat",
            "<workdir>/r2/p800_csr_constructor_autograd_compat.py")
        compat = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(compat)
        compat.install()


class _Finder:
    _csr_compat_hook = True

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "flagos_op.runtime":
            return None
        for finder in tuple(sys.meta_path):
            if finder is self or getattr(finder, "_csr_compat_hook", False):
                continue
            find = getattr(finder, "find_spec", None)
            if find is None:
                continue
            spec = find(fullname, path, target)
            if spec is not None:
                if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _Loader(spec.loader)
                return spec
        return None


if not any(getattr(f, "_csr_compat_hook", False) for f in sys.meta_path):
    sys.meta_path.insert(0, _Finder())
