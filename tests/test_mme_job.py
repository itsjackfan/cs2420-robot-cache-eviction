"""CPU-only job supervision smoke tests; uv and HTTP calls are mocked."""
import os
from pathlib import Path
import subprocess

import pytest


@pytest.mark.parametrize("mode,expected,message", [
    ("success", 0, ""),
    ("timeout", 1, "health check timed out"),
    ("server_dies", 1, "Server exited while client was running"),
    ("client_fails", 7, ""),
])
def test_job_bootstrap_and_supervision(tmp_path, mode, expected, message):
    script = Path(__file__).parents[1] / "scripts/tmp_train-gan/teacher/window.sbatch"
    binary = tmp_path / "bin"
    binary.mkdir()
    uv = binary / "uv"
    uv.write_text('''#!/bin/bash
case "$*" in
  *serve_window.py*)
    if [[ "$MODE" == server_dies ]]; then /bin/sleep 0.2; exit 9; fi
    exec /bin/sleep 60 ;;
  *src.mme_causal*)
    if [[ "$MODE" == server_dies ]]; then exec /bin/sleep 60; fi
    if [[ "$MODE" == client_fails ]]; then exit 7; fi
    exit 0 ;;
  *) exit 99 ;;
esac
''')
    curl = binary / "curl"
    curl.write_text('#!/bin/bash\n[[ "$MODE" != timeout ]]\n')
    uv.chmod(0o755)
    curl.chmod(0o755)
    (tmp_path / "EXPERIMENT_LOG.md").write_text("`smoke`\n")
    env = {k: v for k, v in os.environ.items() if k not in ("RCE_OUT_ROOT", "OPENPI_DATA_HOME")}
    env.update(PATH=f"{binary}:{env['PATH']}", SLURM_SUBMIT_DIR=str(tmp_path), SLURM_JOB_ID="123",
               MME_REPO=str(tmp_path), MME_CKPT=str(tmp_path), STARTUP_TIMEOUT="0", MODE=mode)
    result = subprocess.run(["bash", str(script), "smoke", "BinFill", "1"], env=env,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == expected, result.stdout + result.stderr
    assert message in result.stdout
    assert (tmp_path / "outputs/train-gan/smoke").is_dir()
