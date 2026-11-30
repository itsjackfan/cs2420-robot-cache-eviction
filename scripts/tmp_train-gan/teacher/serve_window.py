import argparse
import hashlib
import logging
import os
from pathlib import Path
import subprocess
import sys

from src.mme_window import WindowPolicy


def main(policy_type=WindowPolicy, extra_sources=()):
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    repo = args.repo.resolve()
    checkpoint = args.checkpoint.resolve()
    root = Path(__file__).resolve().parents[3]
    digest = hashlib.sha256()
    for path in (root / "src/mme_window.py", root / "src/mme_causal.py", Path(__file__), *extra_sources):
        digest.update(path.read_bytes())
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if not revision.startswith("ac846a9"):
        parser.error("Use the teacher's pinned upstream revision ac846a9")
    subprocess.run(["git", "-C", str(repo), "diff", "--exit-code", "HEAD", "--", "src", "packages"], check=True)
    sys.path[:0] = [str(repo / "src"), str(repo / "packages/openpi-client/src")]
    os.chdir(repo)
    from mme_vla_suite.policies.policy_config import create_trained_policy
    from mme_vla_suite.serving import websocket_policy_server as serving
    from mme_vla_suite.training.config import get_config

    class Server(serving.WebsocketPolicyServer):
        async def run(self):
            async with serving._server.serve(self._handler, self._host, self._port, compression=None,
                                            max_size=None, ping_interval=None,
                                            process_request=serving._health_check) as server:
                logging.info("%s server listening on port %s", policy_type.__name__, self._port)
                await server.serve_forever()

    policy = policy_type(create_trained_policy(get_config("mme_vla_suite"), checkpoint))
    metadata = {**policy.metadata, "upstream_commit": revision, "checkpoint": str(checkpoint),
                "adapter_sha256": digest.hexdigest()}
    Server(policy, host="0.0.0.0", port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
