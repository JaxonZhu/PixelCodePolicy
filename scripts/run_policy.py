"""Load one released policy and run policy decisions on recorded or synthetic inputs.

Examples
--------
Check that a policy loads and answers (synthetic gray images, so this tests the
interface, not task behaviour):

    python scripts/run_policy.py real_world/small_pin_insertion/policy

Run one decision on your own recorded observation:

    python scripts/run_policy.py real_world/small_pin_insertion/policy --observation obs.npz

``obs.npz`` holds ``state`` (16 values for RAW16 or 13 for h1_2_right)
and one uint8 HxWx3 RGB image per camera the policy declares, named
``head``, ``wrist_1``, ``wrist_2`` (ALOHA) or ``head``, ``left_wrist``,
``right_wrist`` (YAM). The policy's manifest lists the cameras it uses.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcp_runtime as rt  # noqa: E402


def recorded_state_guess(bundle_dir, layout=rt.RAW16):
    """Use a plausible row from the policy's parameter files or a synthetic pose."""
    for path in sorted(Path(bundle_dir).rglob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as data:
                for key in data.files:
                    array = data[key]
                    if array.dtype.kind != "f" or array.ndim < 2 or array.shape[-1] != layout.width:
                        continue
                    rows = array.reshape(-1, layout.width)
                    for row in rows[:64]:
                        if not np.isfinite(row).all():
                            continue
                        quats_ok = all(np.linalg.norm(row[p]) > 0.5 for p in layout.quaternions)
                        hand_ok = all(0.0 <= row[g] <= 1.0 for g in layout.hand_indices)
                        if quats_ok and hand_ok:
                            return row.astype(np.float32), f"{path.name}:{key}"
        except Exception:
            continue
    if layout == rt.RAW16:
        neutral = [0.0, 0.25, 0.25, 1, 0, 0, 0, 0.0,
                   0.0, -0.25, 0.25, 1, 0, 0, 0, 0.0]
    else:
        neutral = [0.0, -0.25, 0.25, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    return np.asarray(neutral, dtype=np.float32), "neutral pose"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path, help="policy directory (contains policy.py and manifest.json)")
    parser.add_argument("--observation", type=Path, help="NPZ with 'state' and one image per declared camera")
    parser.add_argument("--decisions", type=int, default=3, help="number of policy decisions to run")
    parser.add_argument("--execute", type=int, default=16,
                        help="actions reported as issued after each decision (the task's execution prefix)")
    parser.add_argument("--json", action="store_true", help="print one JSON summary line")
    args = parser.parse_args()

    summary = {"bundle": str(args.bundle), "loaded": False, "decisions": 0}
    try:
        started = time.perf_counter()
        policy, manifest = rt.load_bundle(args.bundle)
        layout = rt.get_action_layout(manifest)
        summary.update(loaded=True, load_seconds=round(time.perf_counter() - started, 3),
                       task=manifest.get("task"), version=manifest.get("version"),
                       cameras=manifest.get("observation_cameras") or ["head"])
        cameras = manifest.get("observation_cameras") or ["head"]
        if args.observation:
            data = np.load(args.observation, allow_pickle=False)
            state = data["state"]
            images = {name: data[name] for name in cameras}
            summary["inputs"] = str(args.observation)
        else:
            state, source = recorded_state_guess(args.bundle, layout)
            gray = np.full((rt.IMAGE_SIZE[1], rt.IMAGE_SIZE[0], 3), 128, dtype=np.uint8)
            images = {name: gray for name in cameras}
            summary["inputs"] = f"synthetic gray images; state from {source}"
        policy.reset()
        issued = 0
        latencies = []
        for decision in range(args.decisions):
            observation = rt.make_observation(manifest, images["head"], state, views=images,
                                              first=decision == 0, action_index=issued,
                                              timestamp=float(decision))
            started = time.perf_counter()
            chunk = rt.check_actions(policy.predict(observation, horizon=16), manifest=manifest)
            latencies.append(time.perf_counter() - started)
            summary["decisions"] = decision + 1
            debug = rt.debug_state(policy)
            if decision == 0 and not args.json:
                np.set_printoptions(precision=3, suppress=True, linewidth=140)
                print(f"Loaded {manifest.get('task')} ({manifest.get('version')}), cameras {cameras}")
                print(f"First action chunk (16 x {layout.name}):")
                print(chunk)
            if isinstance(debug, dict) and debug.get("terminal"):
                summary["terminal_at_decision"] = decision
                break  # a terminal decision issues no action
            for action in chunk[: args.execute]:
                policy.on_action_issued(action.copy())
                issued += 1
        summary["predict_ms_median"] = round(1000 * float(np.median(latencies)), 2)
        summary["debug_keys"] = sorted(debug)[:12] if isinstance(debug, dict) else []
        summary["ok"] = True
    except Exception as error:  # report, do not hide
        summary["ok"] = False
        summary["stage"] = "decision" if summary["loaded"] else "load"
        summary["error"] = f"{type(error).__name__}: {error}"[:500]
    if args.json:
        print(json.dumps(summary))
    else:
        for key, value in summary.items():
            print(f"{key}: {value}")
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
