# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "pin==4.1.0", "numpy==2.4.6", "scipy==1.15.3", "opencv-python==4.11.0.86",
#     "pyarrow==18.1.0", "zarr==2.18.7",
# ]
# ///
"""Check H1-2 Zarr poses against Pinocchio using the original LeRobot joints.

uv run --python 3.11 scripts/verify_h1_2_fk.py SOURCE OUTPUT.zarr [--urdf FILE]
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import pyarrow as pa
import pyarrow.parquet as pq
import zarr


URDF_URL = (
    "https://raw.githubusercontent.com/unitreerobotics/unitree_ros/"
    "743b282fe037feace1e4a4b7e3439fbbdb16c4b6/robots/h1_2_description/h1_2.urdf"
)
URDF_SHA256 = "504b0cc9ea5311044876f4be4e3148fbc285aa1439e33b19d93c357a7468066c"
BASE, TIP = "pelvis", "right_wrist_yaw_link"
# Pinocchio's joint indices are independent of the recorded motor indices.
# The two H1-2 descriptions name the same consecutive elbow/forearm axes differently.
JOINTS = {
    "WaistYaw.q": "torso_joint",
    "RightShoulderPitch.q": "right_shoulder_pitch_joint",
    "RightShoulderRoll.q": "right_shoulder_roll_joint",
    "RightShoulderYaw.q": "right_shoulder_yaw_joint",
    "RightElbow.q": "right_elbow_joint",
    "RightWristRoll.q": "right_wrist_roll_joint",
    "RightWristPitch.q": "right_wrist_pitch_joint",
    "RightWristYaw.q": "right_wrist_yaw_joint",
}
JOINT_ALIASES = {
    "right_elbow_pitch_joint": "right_elbow_joint",
    "right_elbow_roll_joint": "right_wrist_roll_joint",
}
HAND = ("Pinky", "Ring", "Middle", "Index", "ThumbBend", "ThumbRotate")


def load_model(path):
    if path is None:
        with urlopen(URDF_URL, timeout=30) as response:
            contents = response.read()
    else:
        contents = path.read_bytes()
    digest = sha256(contents).hexdigest()
    if path is None and digest != URDF_SHA256:
        raise ValueError("Unexpected Unitree URDF checksum")
    print(f"Pinocchio {pin.__version__}, URDF SHA-256 {digest}")
    robot = ET.fromstring(contents)
    # The official URDF uses unnamed visual materials. Skip rendering geometry
    # only. Pinocchio receives every original joint, origin, axis and limit.
    for link in robot.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    model = pin.buildModelFromXML(ET.tostring(robot, encoding="unicode"))
    if not all(model.existFrame(name) for name in (BASE, TIP)):
        raise ValueError(f"Expected frames {BASE} and {TIP}")
    return model, contents


def reference_indices(model):
    """Follow Pinocchio's parent links from the wrist to the pelvis."""
    joint = model.frames[model.getFrameId(TIP)].parentJoint
    stop = model.frames[model.getFrameId(BASE)].parentJoint
    path = []
    while joint != stop:
        if joint == 0 or model.joints[joint].nq != 1:
            raise ValueError(f"Invalid joint path from {TIP} to {BASE}")
        path.append(joint)
        joint = model.parents[joint]
    path.reverse()
    names = [model.names[i] for i in path]
    if [JOINT_ALIASES.get(n, n) for n in names] != list(JOINTS.values()):
        raise ValueError(f"Unexpected active joints in the right arm: {names}")
    return [model.joints[i].idx_q for i in path]


def compare(label, model, indices, angles, poses):
    """Euclidean distance and the angle of the relative rotation, invariant to q vs -q."""
    if poses.shape != (len(angles), 13) or not len(angles):
        raise ValueError(f"{label}: expected {len(angles)} rows of width 13, got {poses.shape}")
    if not np.isfinite(poses).all() or not np.isfinite(angles).all():
        raise ValueError(f"{label}: non-finite inputs")
    data = model.createData()
    q = pin.neutral(model)
    base, tip = model.getFrameId(BASE), model.getFrameId(TIP)
    distance = np.empty(len(poses))
    angle = np.empty(len(poses))
    for i, (joint_values, row) in enumerate(zip(angles, poses.astype(np.float64))):
        q[indices] = joint_values
        pin.framesForwardKinematics(model, data, q)
        expected = data.oMf[base].actInv(data.oMf[tip])
        distance[i] = np.linalg.norm(expected.translation - row[:3])
        quat = row[3:7]
        norm = np.linalg.norm(quat)
        if abs(norm - 1) > 1e-6:
            raise ValueError(f"{label}: invalid quaternion norm {norm} at row {i}")
        actual = pin.Quaternion(*(quat / norm)).matrix()  # w, x, y, z
        angle[i] = np.linalg.norm(pin.log3(expected.rotation.T @ actual))
    print(f"{label} ({len(poses)} rows)  max position {distance.max() * 1000:.6g} mm"
          f"  max orientation {np.degrees(angle.max()):.6g} deg")
    # Numerical tolerances for float32 conversion, not physical accuracy limits.
    if not (distance.max() <= 1e-6 and angle.max() <= 1e-6):
        raise ValueError(f"{label}: worst position row {distance.argmax()}, "
                         f"worst rotation row {angle.argmax()} (limit 1e-6 m and 1e-6 rad)")


def verify(source, output, urdf):
    if urdf is None and (source / "h1_2.urdf").exists():
        urdf = source / "h1_2.urdf"
    model, contents = load_model(urdf)
    indices = reference_indices(model)
    root = zarr.open_group(str(output), mode="r")
    digest = root.attrs.get("urdf_sha256")
    if digest and digest != sha256(contents).hexdigest():
        raise ValueError("The selected URDF differs from the one used for conversion")
    if (root.attrs["action_layout"] != "h1_2_right" or root.attrs["reference_frame"] != BASE
            or root.attrs["end_effectors"] != [TIP]):
        raise ValueError("Unexpected H1-2 layout or coordinate frames")
    provenance = root.attrs["action_provenance"]
    if provenance not in ("action[t]", "observation.state[t+1]"):
        raise ValueError(f"Unknown target provenance {provenance!r}")
    shift = int(provenance == "observation.state[t+1]")
    info = json.loads((source / "meta/info.json").read_text())
    rows = pq.read_table(source / "data", columns=[
        "episode_index", "frame_index", "observation.state", "action",
    ]).sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    ids, lengths = np.unique(rows["episode_index"].to_numpy(), return_counts=True)
    ends = np.cumsum(lengths)
    frame = np.arange(len(rows)) - np.repeat(ends - lengths, lengths)
    if (np.any(lengths <= shift) or not np.array_equal(rows["frame_index"], frame)
            or root.attrs["episodes"] != [str(i) for i in ids]
            or not np.array_equal(root["meta/episode_ends"][:], np.cumsum(lengths - shift))):
        raise ValueError("Episode or frame boundaries do not match")
    print(f"{len(ids)} episodes, {BASE} -> {TIP}, target {provenance}")
    current = np.flatnonzero(frame < np.repeat(lengths - shift, lengths))
    low, high = model.lowerPositionLimit[indices], model.upperPositionLimit[indices]
    for key, column, frames in (
        ("state", "observation.state", current),
        ("action", "observation.state" if shift else "action", current + shift),
    ):
        names = info["features"][column]["names"]
        raw = np.asarray(rows[column].to_pylist())[frames]
        angles = raw[:, [names.index(name) for name in JOINTS]]
        poses = root[f"data/{key}"][:]
        compare(key, model, indices, angles, poses)
        hand = raw[:, [names.index(f"RightHand{name}.q") for name in HAND]]
        if not np.array_equal(poses[:, 7:], hand.astype(np.float32)):
            raise ValueError(f"{key}: right hand channels do not match the source")
        outside = np.any((angles < low) | (angles > high), axis=1)
        print(f"{key}: six hand channels match, {outside.sum()} rows outside URDF joint limits")

    # The recorded waist barely moves. Also exercise axes individually and
    # across the URDF limits, without using the converter for reference poses.
    if __package__:
        from .convert_h1_2_to_zarr import DEFAULT_CHAIN, right_wrist_and_hand, urdf_chain
    else:
        from convert_h1_2_to_zarr import DEFAULT_CHAIN, right_wrist_and_hand, urdf_chain

    chain = urdf_chain(contents)[0] if urdf is not None else DEFAULT_CHAIN
    sample = np.random.default_rng(42).uniform(low, high, (1000, len(indices)))
    unit = 0.2 * np.eye(len(indices))
    probes = np.vstack([np.zeros(len(indices)), unit, -unit, sample])
    names = info["features"]["observation.state"]["names"]
    inputs = np.zeros((len(probes), len(names)))
    inputs[:, [names.index(name) for name in JOINTS]] = probes
    predicted = right_wrist_and_hand(pa.array(inputs.tolist()), names, chain)
    compare("zero, single-joint and random tests", model, indices, probes, predicted)
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="original LeRobot v3 directory")
    parser.add_argument("output", type=Path, help="converted right-arm Zarr to read")
    parser.add_argument("--urdf", type=Path, help="H1-2 URDF (default: SOURCE/h1_2.urdf, then pinned Unitree model)")
    args = parser.parse_args()
    verify(args.source, args.output, args.urdf)
