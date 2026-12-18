"""Check production resources before metered calls."""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


class InfrastructureError(Exception):
    pass


def preflight_env_check(output_dir, task):
    names = ["DEEPSEEK_MODEL","DEEPSEEK_BASE_URL","DEEPSEEK_API_KEY","DASHSCOPE_API_KEY","QWEN_BASE_URL","QWEN_MODEL","WAN_WORKSPACE_ID"]
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        raise InfrastructureError("Missing provider settings: " + ", ".join(missing))
    if not re.fullmatch(r"[A-Za-z0-9-]+", os.environ["WAN_WORKSPACE_ID"]):
        raise InfrastructureError("Invalid WAN_WORKSPACE_ID")
    sandbox = Path(os.environ.get("BIOVIDEO_SANDBOX","/autodl-tmp/code2biovideo/sandbox_exec.py"))
    if sys.platform != "linux" or not sandbox.exists():
        return
    root = Path(output_dir).resolve()
    root.mkdir(exist_ok=True,parents=True)
    # Match the launcher's ownership of the attempt, keeping parent directories private.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        probe = Path(tmp)
        if os.geteuid()==0:
            os.chown(probe,62001,62001)
        elif os.geteuid()!=62001:
            raise InfrastructureError("Sandbox preflight requires launcher privileges")
        code = """import os,sys
from pathlib import Path
if os.geteuid()==0:
    os.setgroups([])
    os.setgid(62001)
    os.setuid(62001)
p=Path(sys.argv[1])
for parent in reversed(p.parents):
    if not os.access(parent,os.X_OK):
        print(parent)
        sys.exit(2)
f=p/'probe'
f.write_bytes(b'x')
assert f.read_bytes()==b'x'
"""
        res = subprocess.run([sys.executable,"-c",code,str(probe)],capture_output=True,text=True)
        if res.returncode:
            import shlex
            parent = shlex.quote(res.stdout.strip() or str(root))
            raise InfrastructureError(f"Sandbox UID 62001 cannot access output. Check traversal: setfacl -m u:62001:--x {parent}")
