#!/usr/bin/env python3
"""Convert Unitree H1-2 LeRobot v3 to right-arm and right-hand Zarr v2.

uv run --with pyarrow==18.1.0 scripts/convert_h1_2_to_zarr.py SOURCE OUTPUT.zarr --target next-state

Each row stores the right wrist yaw frame relative to the pelvis (xyz in
metres, wxyz quaternion) followed by six unmodified Inspire hand channels.
Use --urdf FILE or put h1_2.urdf in SOURCE to use the robot's own geometry.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
import zarr


CAMERAS = {
    "head_camera": "observation.images.head_camera",
    "wrist_2_camera": "observation.images.right_wrist_camera",
}
WIDTH, HEIGHT, CHUNK = 320, 240, 16

# Fallback for datasets without a URDF. Unitree unitree_ros at 743b282f.
# Each step is (input feature, origin xyz in metres, origin rpy in radians, axis).
DEFAULT_CHAIN = (
    ("WaistYaw.q", (0, 0, 0), (0, 0, 0), (0, 0, 1)),
    ("RightShoulderPitch.q", (0, -0.14806, 0.42333), (-0.2618, 0, 0), (0, 1, 0)),
    ("RightShoulderRoll.q", (0.0342, -0.061999, -0.0060011), (0.2618, 0, 0), (1, 0, 0)),
    ("RightShoulderYaw.q", (-0.0342, 0, -0.1456), (0, 0, 0), (0, 0, 1)),
    ("RightElbow.q", (0.006, -0.0329, -0.182), (0, 0, 0), (0, 1, 0)),
    ("RightWristRoll.q", (0.121, 0.0329, -0.011), (0, 0, 0), (1, 0, 0)),
    ("RightWristPitch.q", (0.087, 0, 0), (0, 0, 0), (0, 1, 0)),
    ("RightWristYaw.q", (0.020, 0, 0), (0, 0, 0), (0, 0, 1)),
)
JOINT_FEATURES = {
    "torso_joint": "WaistYaw.q",
    "right_shoulder_pitch_joint": "RightShoulderPitch.q",
    "right_shoulder_roll_joint": "RightShoulderRoll.q",
    "right_shoulder_yaw_joint": "RightShoulderYaw.q",
    "right_elbow_joint": "RightElbow.q",
    "right_elbow_pitch_joint": "RightElbow.q",
    "right_wrist_roll_joint": "RightWristRoll.q",
    "right_elbow_roll_joint": "RightWristRoll.q",
    "right_wrist_pitch_joint": "RightWristPitch.q",
    "right_wrist_yaw_joint": "RightWristYaw.q",
}
RIGHT_HAND = (
    "RightHandPinky.q", "RightHandRing.q", "RightHandMiddle.q",
    "RightHandIndex.q", "RightHandThumbBend.q", "RightHandThumbRotate.q",
)


def urdf_chain(contents):
    """Read the pelvis-to-wrist path, including any intermediate fixed links."""
    def vector(element, key, default="0 0 0"):
        value = default if element is None else element.get(key, default)
        result = np.array(value.split(), dtype=float)
        if result.shape != (3,) or not np.isfinite(result).all():
            raise ValueError(f"Invalid URDF {key}: {value!r}")
        return result

    robot = ET.fromstring(contents)
    joints = robot.findall("joint")
    by_child = {j.find("child").attrib["link"]: j for j in joints}
    if len(by_child) != len(joints):
        raise ValueError("Multiple joints have the same child link")
    chain, mapping = [], {}
    link = "right_wrist_yaw_link"
    while link != "pelvis":
        joint = by_child.pop(link, None)
        if joint is None:
            raise ValueError(f"Broken URDF path from right wrist to pelvis at {link}")
        name, kind = joint.attrib["name"], joint.attrib["type"]
        origin = joint.find("origin")
        xyz, rpy = vector(origin, "xyz"), vector(origin, "rpy")
        feature, axis = None, None
        if kind != "fixed":
            if kind != "revolute" or name not in JOINT_FEATURES:
                raise ValueError(f"Unsupported joint {name!r} ({kind}) in right arm")
            feature = JOINT_FEATURES[name]
            mapping[feature] = name
            axis = vector(joint.find("axis"), "xyz", "1 0 0")
            if not np.isclose(np.linalg.norm(axis), 1):
                raise ValueError(f"Expected a unit axis for {name}")
        chain.append((feature, xyz, rpy, axis))
        link = joint.find("parent").attrib["link"]
    chain.reverse()
    if [s[0] for s in chain if s[0]] != [s[0] for s in DEFAULT_CHAIN]:
        raise ValueError("Expected H1-2 waist and seven right arm joints in kinematic order")
    return chain, mapping


def right_wrist_and_hand(column, names, chain=DEFAULT_CHAIN):
    values = np.asarray(column.to_pylist(), dtype=np.float64)
    if values.shape != (len(column), len(names)) or len(set(names)) != len(names):
        raise ValueError("Expected a unique feature name for each H1-2 input column")
    required = [s[0] for s in chain if s[0]] + list(RIGHT_HAND)
    missing = set(required).difference(names)
    if missing:
        raise ValueError(f"Missing H1-2 features: {sorted(missing)}")
    q = values[:, [names.index(name) for name in required]]
    if not np.isfinite(q).all():
        raise ValueError("Non-finite waist, right arm or right hand values")
    angles = dict(zip(required, q.T))
    rotation = Rotation.identity(len(q))
    position = np.zeros((len(q), 3))
    for feature, origin, rpy, axis in chain:
        position += rotation.apply(origin)
        rotation = rotation * Rotation.from_euler("xyz", rpy)
        if feature is not None:
            rotation = rotation * Rotation.from_rotvec(angles[feature][:, None] * axis)
    hand = q[:, -len(RIGHT_HAND):]
    if np.any((hand < 0) | (hand > 1)):
        raise ValueError("Expected normalized right hand positions in [0, 1]")
    return np.column_stack((position, rotation.as_quat(scalar_first=True), hand)).astype(np.float32)


def write_video(source, info, episode, key, target, start, count):
    prefix = f"videos/{key}/"
    path = source / info["video_path"].format(
        video_key=key, chunk_index=episode[prefix + "chunk_index"],
        file_index=episode[prefix + "file_index"],
    )
    fps = info["fps"]
    first = round(episode[prefix + "from_timestamp"] * fps)
    end = round(episode[prefix + "to_timestamp"] * fps)
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened() or not np.isclose(video.get(cv2.CAP_PROP_FPS), fps):
            raise ValueError(f"Cannot read {path} at {fps} fps")
        if end - first != episode["length"] or end > round(video.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError(f"Video and episode lengths disagree for {path}")
        if first and not video.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError(f"Cannot seek to frame {first} of {path}")
        for i in range(0, count, CHUNK):
            batch = np.empty((min(CHUNK, count - i), HEIGHT, WIDTH, 3), dtype=np.uint8)
            for j in range(len(batch)):
                ok, frame = video.read()
                if not ok:
                    raise ValueError(f"Missing frame {first + i + j} of {path}")
                frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                batch[j] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            target[start + i:start + i + len(batch)] = batch
    finally:
        video.release()


def convert(source, output, target, urdf=None):
    if output.suffix != ".zarr" or output.exists() or output.is_symlink():
        raise ValueError(f"Choose a new output directory ending in .zarr: {output}")
    info = json.loads((source / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0" or info["robot_type"] != "unitree_h1_2":
        raise ValueError("Expected a unitree_h1_2 LeRobot v3.0 dataset")
    episodes = pq.read_table(source / "meta/episodes").sort_by("episode_index").to_pylist()
    rows = pq.read_table(source / "data", columns=[
        "index", "episode_index", "frame_index", "timestamp", "observation.state", "action",
    ]).sort_by("index")
    if not episodes or len(episodes) != info["total_episodes"] or len(rows) != info["total_frames"]:
        raise ValueError("Episode or frame count differs from meta/info.json")
    shift = int(target == "next-state")
    lengths = np.asarray([ep["length"] for ep in episodes], dtype=np.int64)
    ends = np.cumsum(lengths)
    if np.any(lengths <= shift) or ends[-1] != len(rows):
        raise ValueError("Invalid episode lengths")
    ids = [ep["episode_index"] for ep in episodes]
    starts = ends - lengths
    indices = np.arange(len(rows))
    frames = indices - np.repeat(starts, lengths)
    timestamps = rows["timestamp"].to_numpy()
    if (len(set(ids)) != len(ids) or not np.array_equal(rows["index"], indices)
            or not np.array_equal(rows["episode_index"], np.repeat(ids, lengths))
            or not np.array_equal(rows["frame_index"], frames)
            or not np.allclose(timestamps, frames / info["fps"], atol=1e-5)):
        raise ValueError("Unexpected frame order, episode boundaries or timestamps")

    chain, model_info = DEFAULT_CHAIN, {"fk_model": "unitree_ros@743b282f"}
    if urdf is None and (source / "h1_2.urdf").exists():
        urdf = source / "h1_2.urdf"
    if urdf is not None:
        contents = urdf.read_bytes()
        chain, mapping = urdf_chain(contents)
        model_info = {"fk_model": urdf.name, "urdf_sha256": sha256(contents).hexdigest(),
                      "urdf_joint_mapping": mapping}
    print(f"Right wrist FK model: {model_info['fk_model']}")
    features = info["features"]
    states = right_wrist_and_hand(rows["observation.state"], features["observation.state"]["names"], chain)
    keep = np.ones(len(rows), dtype=bool)
    if shift:
        keep[ends - 1] = False  # Never pair the last image with the next episode.
        actions = states[np.flatnonzero(keep) + 1]
    else:
        actions = right_wrist_and_hand(rows["action"], features["action"]["names"], chain)
    counts = lengths - shift
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as tmp:
        store = Path(tmp) / "dataset.zarr"
        root = zarr.open_group(str(store), mode="w", zarr_version=2)
        root.attrs.update({
            **model_info,
            "episodes": [str(i) for i in ids], "fps": info["fps"],
            "source_format": "LeRobot v3.0", "robot_type": info["robot_type"],
            "camera_mapping": CAMERAS, "reference_frame": "pelvis",
            "end_effectors": ["right_wrist_yaw_link"],
            "action_layout": "h1_2_right",
            "state_action_names": ["x", "y", "z", "qw", "qx", "qy", "qz", *RIGHT_HAND],
            "action_provenance": "observation.state[t+1]" if shift else "action[t]",
        })
        root.create_group("meta")["episode_ends"] = np.cumsum(counts)
        data = root.create_group("data")
        data["state"] = states[keep]
        data["action"] = actions
        data["timestamp"] = timestamps[keep].astype(np.float64)
        cameras = {
            name: data.create_dataset(name, shape=(len(actions), HEIGHT, WIDTH, 3),
                                      chunks=(CHUNK, HEIGHT, WIDTH, 3), dtype="uint8")
            for name in CAMERAS
        }
        start = 0
        for ep, count in zip(episodes, counts.tolist()):
            for name, key in CAMERAS.items():
                write_video(source, info, ep, key, cameras[name], start, count)
            start += count
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        store.rename(output)
    print(f"Wrote {len(episodes)} episodes ({len(actions)} frames) to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--urdf", type=Path, help="H1-2 URDF (default: SOURCE/h1_2.urdf if present, else built-in geometry)")
    parser.add_argument("--target", choices=("recorded", "next-state"), default="recorded",
                        help="use action[t] (default), or state[t+1] and omit each final image")
    args = parser.parse_args()
    try:
        convert(args.source, args.output, args.target, args.urdf)
    except (KeyError, OSError, ValueError, ET.ParseError, cv2.error) as exc:
        parser.exit(1, f"Conversion failed: {exc}\n")
