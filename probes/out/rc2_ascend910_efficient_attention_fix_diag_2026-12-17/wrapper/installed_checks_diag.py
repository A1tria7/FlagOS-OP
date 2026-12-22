"""Run the RC2 kit's installed_checks.py against a diagnostic (non-release) wheel.

The only difference from the kit entry point is that the pinned wheel SHA256 is
replaced by the SHA256 of the wheel found in the given qualification directory.
Everything else (clean-environment, preflight, install, verify, qualification,
counter-examples, disable, uninstall, restore) is the kit's own code.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

KIT_CHECKS = Path("/root/rc2/FlagOS-OP-0.17.0rc2-platform-tests/installed_checks.py")
spec = importlib.util.spec_from_file_location("installed_checks", KIT_CHECKS)
kit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kit)
qual = Path(sys.argv[sys.argv.index("--qual") + 1]).resolve()
kit.DIGEST = hashlib.sha256((qual / kit.WHEEL).read_bytes()).hexdigest()
print("diagnostic wheel sha256:", kit.DIGEST, flush=True)
raise SystemExit(kit.main())
