"""Serve an MME-VLA checkpoint with FrameSamp or a rolling last-32-frame window."""
import argparse
import hashlib
import logging
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=("framesamp", "window"), required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    repo, checkpoint = args.repo.resolve(), args.checkpoint.resolve()
    policy_path = root / f"src/mme_{args.policy}.py"
    adapter_paths = [root / "src/mme_window.py", policy_path]
    if args.policy == "framesamp":
        adapter_paths.append(root / "src/mme_framesamp.py")
    digest = hashlib.sha256()
    for path in [Path(__file__), *adapter_paths]:
        digest.update(path.read_bytes())
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    sys.path.insert(0, str(root))
    if args.policy == "framesamp":
        from src.mme_framesamp import FrameSampPolicy
        policy_type = FrameSampPolicy
    else:
        from src.mme_window import WindowPolicy
        policy_type = WindowPolicy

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
                logging.info("%s server listening on %s:%s", args.policy, self._host, self._port)
                await server.serve_forever()

    logging.basicConfig(level=logging.INFO, force=True)
    policy = policy_type(create_trained_policy(get_config("mme_vla_suite"), checkpoint))
    metadata = {**policy.metadata, "upstream_commit": revision, "checkpoint": str(checkpoint),
                "adapter_sha256": digest.hexdigest()}
    Server(policy, host=args.host, port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
