"""Real FrameSamp inference and a paired continuation from full replay history."""
import argparse

import numpy as np

from src.mme_causal import compare, rollout
from src.mme_framesamp import FrameSampExperiment


def main():
    from openpi_client.websocket_client_policy import MMEVLAWebsocketClientPolicy
    from robomme.env_record_wrapper import BenchmarkEnvBuilder

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    client = MMEVLAWebsocketClientPolicy("localhost", args.port)
    assert client.get_server_metadata()["memory_sampling"] == "uniform_history"
    memory = FrameSampExperiment()
    front, state = np.zeros((256, 256, 3), np.uint8), np.zeros(8, np.float32)
    client.reset()
    memory.send(client, [(front, front, state)] * 101, 101, 0)
    request = {"observation/image": front, "observation/wrist_image": front,
               "observation/state": state, "prompt": "put the objects in the bin", "sample_seed": 7}
    control = client.infer({**request, "drop_frame": -1})
    repeat = client.infer({**request, "drop_frame": -1})
    masked = client.infer({**request, "drop_frame": 0})
    assert np.array_equal(control["memory_frames"], memory.indices(100))
    assert np.array_equal(control["actions"], repeat["actions"])
    assert np.isfinite(masked["actions"]).all()
    assert np.array_equal(masked["memory_mask"], np.r_[np.zeros(16, bool), np.ones(496, bool)])
    block = client.infer({**request, "drop_frame": 0, "drop_block": 5})
    assert np.array_equal(block["memory_mask"], np.repeat(~np.isin(memory.indices(100), range(5)), 16))
    print("PASS: uniform-history FrameSamp, matched noise, and historical-frame key mask", flush=True)
    builder = BenchmarkEnvBuilder(env_id="BinFill", dataset="test", action_space="joint_angle",
                                  gui_render=False, max_steps=40)
    base = rollout(builder, 0, client, seed=7, memory=memory)
    step = int(np.flatnonzero(base["decision"])[-1])
    control, masked = compare(builder, 0, client, base, step, frame=0, seed=123, memory=memory, block=5)
    assert masked["masked_calls"] > 0
    print(f"PASS: full-history replay and paired success: {control['score']} -> {masked['score']}", flush=True)


if __name__ == "__main__":
    main()
