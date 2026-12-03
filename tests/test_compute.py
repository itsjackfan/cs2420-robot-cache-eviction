"""compute/launch.py FASRC subclass; ssh is mocked."""
import subprocess
from pathlib import Path, PurePosixPath

import pytest

from compute.launch import CLUSTER, FASRC
from research_infra.launch import Run

ROOT = PurePosixPath("/n/holylabs/ydu_lab/Lab/jfan425/cs2420-robot-cache-eviction")


@pytest.fixture
def ssh(monkeypatch):
    """Record remote commands; reply with `replies[substring] -> (returncode, stdout, stderr)`."""
    calls, replies = [], {}

    def fake(cmd, cwd=None, stdin=None, check=True):
        calls.append((cmd, cwd, stdin))
        rc, out, err = next((v for k, v in replies.items() if k in cmd), (0, "", ""))
        r = subprocess.CompletedProcess(cmd, rc, out, err)
        if check:
            r.check_returncode()
        return r

    monkeypatch.setattr(CLUSTER, "ssh", fake)
    fake.calls, fake.replies = calls, replies
    return fake


def make_run():
    return Run("probe", "base", [], Path("."), CLUSTER.code_dir("probe"), CLUSTER.out_dir("probe", "base"))


def test_paths():
    assert CLUSTER.code_dir("probe") == ROOT / "code/probe"
    assert CLUSTER.out_dir("probe", "base") == ROOT / "probe/outputs/base"


def test_compose_derives_data_paths():
    cfg = CLUSTER.compose(Run("probe", "base", ["device=cpu"], Path(__file__).parents[1], None, None))
    assert cfg.data.download_dir == str(ROOT / "data/LIBERO") and cfg.data.libero_root == str(ROOT / "LIBERO")


def test_best_queue_picks_earliest_start(ssh):
    ssh.replies.update({"--partition=gpu_requeue": (0, "", "Job 1 to start at 2026-10-26T21:00:00 using 8"),
                        "--partition=kempner_requeue": (0, "", "Job 1 to start at 2026-10-26T20:05:00 using 8")})
    assert CLUSTER.best_queue(make_run()) == ("kempner_requeue", "kempner_ydu_lab")
    assert all("--test-only" in c and cwd == ROOT / "code/probe" for c, cwd, _ in ssh.calls)


def test_submit(ssh):
    ssh.replies.update({"--test-only --partition=gpu_requeue": (0, "", "to start at 2026-10-26T20:00:00"),
                        "--parsable": (0, "4242;cluster\n", "")})
    assert CLUSTER.submit(make_run()) == "4242"
    cmd, cwd, _ = ssh.calls[-1]
    assert cwd == ROOT / "code/probe" and "--partition=gpu_requeue --account=ydu_lab" in cmd
    assert f"--output={ROOT}/probe/outputs/base/slurm-%j.out" in cmd and cmd.endswith(
        f"compute/run.sbatch {ROOT}/probe/outputs/base/config.yaml")
    assert CLUSTER.link(make_run(), "4242") == f"{ROOT}/probe/outputs/base/slurm-4242.out"


def test_remote_fs(ssh):
    ssh.replies["missing"] = (3, "", "")
    ssh.replies["present"] = (0, "x: 1\n", "")
    assert CLUSTER.read_text("/a/missing") is None and CLUSTER.read_text("/a/present") == "x: 1\n"
    CLUSTER.write_text(PurePosixPath("/a/b/config.yaml"), "y: 2\n")
    assert ssh.calls[-1][0] == "mkdir -p /a/b && cat > /a/b/config.yaml" and ssh.calls[-1][2] == "y: 2\n"
    ssh.replies["broken"] = (255, "", "ssh: connect failed")
    with pytest.raises(subprocess.CalledProcessError):
        CLUSTER.read_text("/a/broken")


def test_remote_symlink(ssh):
    CLUSTER.symlink(PurePosixPath("/scratch/u/p/probe"), PurePosixPath("/labs/u/p/probe"))
    assert ssh.calls[-1][0] == ("mkdir -p /scratch/u/p/probe && { [ -e /labs/u/p/probe ] || "
                                "{ mkdir -p /labs/u/p && ln -s /scratch/u/p/probe /labs/u/p/probe; }; }")
    assert CLUSTER.scratch == PurePosixPath("/n/netscratch/ydu_lab/Lab")


def test_check_synced(ssh):
    ssh.replies[".gitinfo"] = (0, "probe abc123\n", "")
    CLUSTER.check_synced("probe", "abc123")
    with pytest.raises(SystemExit, match="research_infra.sync"):
        CLUSTER.check_synced("probe", "def456")


def test_is_a_cluster():
    assert isinstance(CLUSTER, FASRC) and CLUSTER.host == "fasrc" and CLUSTER.rsync_filters == ("--exclude=/.codex", "--exclude=/data")
