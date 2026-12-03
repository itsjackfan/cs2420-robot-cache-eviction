"""FASRC (SLURM over ssh) for this project. Humans only: `uv run python -m research_infra.launch <ablation> "<overrides>"`.
Each job runs compute/run.sbatch from the synced code dir; partition + account = earliest `sbatch --test-only` start."""
import re
import subprocess
from pathlib import PurePosixPath

from research_infra.launch import Cluster, Run

QUEUES = [("gpu_requeue", "ydu_lab"), ("kempner_requeue", "kempner_ydu_lab")]  # gpu_requeue denies kempner_* accounts
MISSING = 3  # exit code of read_text's remote command when the file does not exist


class FASRC(Cluster):
    project = "cs2420-robot-cache-eviction"
    root = PurePosixPath("/n/holylabs/ydu_lab/Lab")
    user = "jfan425"
    host = "fasrc"
    scratch = PurePosixPath("/n/netscratch/ydu_lab/Lab")  # outputs (and data/, via compute/setup.sh) live here
    rsync_filters = ("--exclude=/.codex", "--exclude=/data")

    def project_dir(self) -> PurePosixPath:
        return self.root / self.user / self.project

    def compose(self, run):
        cfg = super().compose(run)
        cfg.data.root = str(self.project_dir() / "data")
        target = cfg.policy._target_
        if target in ("src.policies.mme_vla.FrameSampPolicy", "src.policies.mme_vla.WindowPolicy"):
            teacher = self.root / self.user / "cs2420-rce" / "teacher"
            cfg.policy.server = {
                "policy": "framesamp" if target.endswith("FrameSampPolicy") else "window",
                "repo": str(teacher / "robomme_policy_learning"),
                "checkpoint": str(teacher / "ckpts/perceptual-framesamp-modul/79999"),
                "openpi_data_home": str(teacher / "openpi"),
                "port": cfg.policy.port,
            }
        return cfg

    def ssh(self, cmd: str, cwd=None, stdin=None, check=True) -> subprocess.CompletedProcess:
        cmd = f"cd {cwd} && {cmd}" if cwd else cmd
        return subprocess.run(["ssh", "-o", "BatchMode=yes", self.host, cmd], input=stdin, capture_output=True,
                              text=True, check=check)

    def check_synced(self, exp, commit):
        synced = (self.read_text(self.code_dir(exp) / ".gitinfo") or "").split()[1:]
        if synced != [commit]:
            raise SystemExit(f"{self.host}:{self.code_dir(exp)} is at {synced or 'nothing'}, not {commit}. "
                             "Run `uv run python -m research_infra.sync`.")

    def best_queue(self, run: Run) -> tuple[str, str]:
        """(partition, account) with the earliest start estimate (ISO timestamps sort as strings)."""
        def start(partition, account):
            err = self.ssh(f"sbatch --test-only --partition={partition} --account={account} compute/run.sbatch",
                           cwd=run.code_dir, check=False).stderr
            m = re.search(r"to start at (\S+)", err)
            return m.group(1) if m else "9999"
        return min(QUEUES, key=lambda q: start(*q))

    def sbatch(self, run: Run, partition: str, account: str) -> str:
        return (f"sbatch --parsable --job-name={run.exp}/{run.name} --output={run.out_dir}/slurm-%j.out "
                f"--partition={partition} --account={account} compute/run.sbatch {run.out_dir}/config.yaml")

    def command(self, run):
        return f"cd {run.code_dir} && {self.sbatch(run, '<partition>', '<account>')}  # queue: best of {QUEUES}"

    def submit(self, run):
        return self.ssh(self.sbatch(run, *self.best_queue(run)), cwd=run.code_dir).stdout.strip().split(";")[0]

    def link(self, run, job_id):
        return f"{run.out_dir}/slurm-{job_id}.out"

    def read_text(self, path):
        r = self.ssh(f"if [ -f {path} ]; then cat {path}; else exit {MISSING}; fi", check=False)
        if r.returncode == MISSING:
            return None
        r.check_returncode()
        return r.stdout

    def write_text(self, path, text):
        self.ssh(f"mkdir -p {PurePosixPath(path).parent} && cat > {path}", stdin=text)

    def rmtree(self, path):
        self.ssh(f"rm -rf {path}")

    def symlink(self, target, link):
        self.ssh(f"mkdir -p {target} && {{ [ -e {link} ] || {{ mkdir -p {PurePosixPath(link).parent} && ln -s {target} {link}; }}; }}")


CLUSTER = FASRC()
