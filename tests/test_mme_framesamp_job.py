"""CPU-only FrameSamp entrypoint checks; uv, server, and HTTP are mocked."""
import os
from pathlib import Path
import subprocess

import pytest


@pytest.mark.parametrize("smoke,block", [(False, None), (True, None), (False, "5")])
def test_framesamp_bootstrap_selects_requested_server_and_client(tmp_path, smoke, block):
    binary = tmp_path / "bin"
    binary.mkdir()
    for name, script in {
        "uv": '''#!/bin/bash
printf '%s\\n' "$*" >> "$CALLS"
case "$*" in
  *serve_framesamp.py*) exec /bin/sleep 60 ;;
  *src.mme_framesamp*|*smoke_framesamp.py*) exit 0 ;;
  *) exit 99 ;;
esac
''',
        "curl": "#!/bin/bash\nexit 0\n",
    }.items():
        path = binary / name
        path.write_text(script)
        path.chmod(0o755)
    (tmp_path / "EXPERIMENT_LOG.md").write_text("`framesamp`\n")
    calls = tmp_path / "calls.txt"
    env = {k: v for k, v in os.environ.items()
           if k not in ("MME_SMOKE_ENTRYPOINT", "MME_CUDA_MODULE", "MME_CUDNN_MODULE", "BLOCK")}
    env.update(PATH=f"{binary}:{env['PATH']}", SLURM_SUBMIT_DIR=str(tmp_path), SLURM_JOB_ID="123",
               MME_REPO=str(tmp_path), MME_CKPT=str(tmp_path), RCE_OUT_ROOT=str(tmp_path / "outputs"),
               MME_SERVER_ENTRYPOINT="scripts/tmp_train-gan/teacher/serve_framesamp.py",
               MME_CLIENT_MODULE="src.mme_framesamp", CALLS=str(calls))
    if smoke:
        env["MME_SMOKE_ENTRYPOINT"] = "scripts/tmp_train-gan/teacher/smoke_framesamp.py"
    if block:
        env["BLOCK"] = block
    script = Path(__file__).parents[1] / "scripts/tmp_train-gan/teacher/window.sbatch"
    result = subprocess.run(["bash", str(script), "framesamp", "BinFill", "1"], env=env,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    commands = calls.read_text()
    assert "serve_framesamp.py" in commands
    assert ("smoke_framesamp.py" if smoke else "-m src.mme_framesamp") in commands
    assert smoke or f"--block {block or 1}" in commands
