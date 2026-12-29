"""Launch the real graphical Kingdom Rush 1 window and let a trained AI checkpoint play live!"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kr_ai.env import MAX_SLOTS, MAX_WPS, GEOM_DIM, _unpack_flat
from kr_ai.model import SpatialGraphPolicy
from kr_ai.protocol import VISUAL_LOVE_EXE as LOVE_EXE, VISUAL_GAME_SRC as GAME_SRC

RESP_PREFIX = b"KR_VOBS:"


def main():
    p = argparse.ArgumentParser(description="Watch trained Kingdom Rush 1 AI play live in graphical mode")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to trained .pt checkpoint")
    p.add_argument("--speed", type=int, default=1, help="Visual playback speed multiplier (1, 2, 4)")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=2)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    meta = ckpt.get("meta", {})
    hidden_dim = int(meta.get("hidden_dim", args.hidden_dim))
    num_layers = int(meta.get("num_layers", args.num_layers))
    debiased = bool(meta.get("debiased_slot_logits", False))
    policy = SpatialGraphPolicy(
        hidden_dim=hidden_dim,
        num_heads=4,
        num_layers=num_layers,
        debiased_slot_logits=debiased,
    ).to(device)
    policy.load_state_dict_compat(ckpt["model"], src_debiased=debiased)
    policy.eval()

    env = os.environ.copy()
    env["KR_HEADLESS"] = "0"
    env["KR_VISUAL_AI"] = "1"
    env["KR_WATCH_SPEED"] = str(args.speed)

    print("Launching Kingdom Rush graphical window... Enter any stage/mode and the AI will take over automatically!")
    proc = subprocess.Popen(
        [str(LOVE_EXE), str(GAME_SRC)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
        cwd=str(LOVE_EXE.parent),
        bufsize=65536,
    )

    static_geom = np.zeros((MAX_SLOTS, MAX_WPS, GEOM_DIM), dtype=np.float32)
    try:
        assert proc.stdout is not None and proc.stdin is not None
        while True:
            raw = proc.stdout.readline()
            if not raw:
                break
            if raw.startswith(RESP_PREFIX):
                arr = np.fromstring(raw[len(RESP_PREFIX):].decode("ascii"), sep=" ", dtype=np.float32)
                obs, _ = _unpack_flat(arr, static_geom)
                obs_t = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in obs.items()}
                with torch.no_grad():
                    act_t, _, _, _ = policy.get_action_and_value(obs_t, deterministic=True)
                op, slot, wp = (int(x) for x in act_t[0].cpu().numpy())
                proc.stdin.write(f"A {op} {slot} {wp}\n".encode("ascii"))
                proc.stdin.flush()
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
