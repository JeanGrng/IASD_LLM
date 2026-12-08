"""Side-by-side video of several agents playing one Hopper episode from the same initial state.

    uv run python src/make_videos.py --out videos/medium.mp4 \\
        "BC=checkpoints/bc_medium_s0_step50000.pt" \\
        "DT target 3600=checkpoints/dt_medium_s0_step50000.pt@3600" \\
        "TD3+BC=checkpoints/td3bc_medium_s0_step100000.pt"

Each agent is given as LABEL=CHECKPOINT[@TARGET_RETURN]. Played at real speed (125 simulation
steps per second, every other frame kept). An agent that falls stays frozen, greyed out.
"""
import argparse
import os

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from eval_sweep import ENV_ID, EVAL_SEED, load_policy
from evaluate import rollout

SIZE, SKIP, FPS = 360, 2, 62


def font(size):
    for path in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def annotate(img, label, step, ret, fell):
    im = Image.fromarray(img)
    if fell:
        im = Image.blend(im, Image.new("RGB", im.size, (120, 120, 120)), 0.6)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, SIZE, 46], fill=(255, 255, 255))
    d.text((8, 4), label, fill=(0, 0, 0), font=font(17))
    d.text((8, 25), f"step {step}   return {ret:.0f}" + ("   fell" if fell else ""), fill=(180, 0, 0) if fell else (60, 60, 60), font=font(14))
    return np.asarray(im)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("agents", nargs="+", help="LABEL=CHECKPOINT[@TARGET]")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=EVAL_SEED)
    args = p.parse_args()

    episodes = []
    for spec_str in args.agents:
        label, rest = spec_str.split("=", 1)
        path, _, target = rest.partition("@")
        policy, spec = load_policy(path)
        env = gym.make(ENV_ID, render_mode="rgb_array", width=SIZE, height=SIZE, camera_name="track")
        frames = []
        ret, length = rollout(policy, env, spec, float(target or 0), args.seed, frames=frames)
        env.close()
        episodes.append((label, frames, length < spec.max_ep_len))
        print(f"{label}: return {ret:.0f}, {length} steps", flush=True)

    n = max(len(f) for _, f, _ in episodes)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with imageio.get_writer(args.out, fps=FPS, macro_block_size=None, quality=6) as w:
        for t in list(range(0, n, SKIP)) + [n - 1] * FPS:  # hold the last frame one second
            row = []
            for label, frames, fell in episodes:
                i = min(t, len(frames) - 1)
                img, ret = frames[i]
                row.append(annotate(img, label, i + 1, ret, fell and t >= len(frames) - 1))
            w.append_data(np.concatenate(row, axis=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
