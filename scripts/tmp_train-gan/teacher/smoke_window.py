"""Real server/simulator smoke: 32-frame inference followed by one short paired continuation."""
import argparse

import numpy as np

from src.mme_causal import candidates, compare, rollout


def main():
    from openpi_client.websocket_client_policy import MMEVLAWebsocketClientPolicy
    from robomme.env_record_wrapper import BenchmarkEnvBuilder

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--inference-only", action="store_true")
    args = parser.parse_args()
    client = MMEVLAWebsocketClientPolicy("localhost", args.port)
    front, wrist, state = np.zeros((256, 256, 3), np.uint8), np.zeros((256, 256, 3), np.uint8), np.zeros(8, np.float32)
    client.reset()
    client.add_buffer({"add_buffer": True, "frame_start": 70,
                       "images": np.repeat(front[None, None], 32, axis=0),
                       "state": np.repeat(state[None], 32, axis=0)})
    request = {"observation/image": front, "observation/wrist_image": wrist,
               "observation/state": state, "prompt": "put the objects in the bin", "sample_seed": 7}
    control = client.infer({**request, "drop_frame": -1})
    repeat = client.infer({**request, "drop_frame": -1})
    masked = client.infer({**request, "drop_frame": 80})
    assert np.array_equal(control["memory_frames"], np.arange(70, 102))
    assert np.array_equal(control["actions"], repeat["actions"])
    assert np.isfinite(masked["actions"]).all()
    assert np.array_equal(masked["memory_mask"], np.repeat(np.arange(70, 102) != 80, 16))
    print("PASS: real 32-frame inference, seeded repeatability, and 16-token historical-frame mask", flush=True)
    if args.inference_only:
        return
    builder = BenchmarkEnvBuilder(env_id="BinFill", dataset="test", action_space="joint_angle",
                                  gui_render=False, max_steps=40)
    base = rollout(builder, 0, client, seed=7)
    step, frame = candidates(base, every=1)[0]
    control, masked = compare(builder, 0, client, base, step, frame, seed=123)
    assert masked["masked_calls"] > 0
    print(f"PASS: paired continuation and observation replay; statuses={control['status']},{masked['status']}", flush=True)


if __name__ == "__main__":
    main()
