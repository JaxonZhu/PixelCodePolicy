#!/usr/bin/env python3
"""Convert RoboManipBaselines demonstrations to PixelCodePolicy Zarr v2.

Example:
    uv run scripts/convert_rmb_to_zarr.py /path/to/MujocoUR5eInsert_Dataset30_20250711 \
        /path/to/MujocoUR5eInsert.zarr

Each output row contains the measured pose and the logged command from the
same source row. Poses retain their source coordinate frame and wxyz order.
Timestamp seconds are copied from the episode's HDF5 file. Selected RGB
views retain the original frame cadence.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import h5py
import numpy as np
import zarr


RGB_SUFFIX = "_rgb_image"
VIDEO_SUFFIX = RGB_SUFFIX + ".rmb.mp4"
IMAGE_CHUNK_ROWS = 16
ARM_OFFSETS = {"left": 0, "right": 8}
CAMERA_CANDIDATES = {
    "head_camera": ("head", "front", "overhead_cam"),
    "wrist_1_camera": ("hand", "left/hand", "wrist_cam_left", "left_wrist"),
    "wrist_2_camera": ("right/hand", "wrist_cam_right", "right_wrist"),
}


@dataclass
class EpisodeInfo:
    path: Path
    rows: int
    arms: int
    env: str
    cameras: set[str]


def episode_paths(source):
    def is_episode(path):
        suffix = path.suffix.lower()
        return (suffix == ".rmb" and path.is_dir()) or (
            suffix == ".hdf5" and path.is_file()
        )

    if is_episode(source):
        return [source]
    if source.is_dir():
        paths = sorted(path for path in source.iterdir() if is_episode(path))
        if paths:
            return paths
    raise ValueError(f"No .rmb directories or .hdf5 episodes found at {source}")


def hdf5_path(episode):
    return episode / "main.rmb.hdf5" if episode.is_dir() else episode


def dataset(h5, key):
    value = h5.get(key)
    if not isinstance(value, h5py.Dataset):
        raise ValueError(f"{h5.filename}: missing dataset {key!r}")
    return value


def inspect_episode(path):
    with h5py.File(hdf5_path(path), "r") as h5:
        pose = dataset(h5, "measured_eef_pose")
        if pose.ndim != 2 or pose.shape[1] not in (7, 14) or pose.shape[0] == 0:
            raise ValueError(
                f"{path}: expected nonempty measured_eef_pose with shape (T, 7 or 14), "
                f"got {pose.shape}"
            )
        rows, pose_width = pose.shape
        env = h5.attrs.get("env", "")
        if isinstance(env, bytes):
            env = env.decode("utf-8", errors="replace")
        cameras = set()
        if path.is_dir():
            cameras.update(
                video.relative_to(path).as_posix()[:-len(VIDEO_SUFFIX)]
                for video in path.rglob(f"*{VIDEO_SUFFIX}") if video.is_file()
            )
        else:
            def collect_camera(key, value):
                if isinstance(value, h5py.Dataset) and key.endswith(RGB_SUFFIX):
                    cameras.add(key[:-len(RGB_SUFFIX)])

            h5.visititems(collect_camera)
    return EpisodeInfo(path, rows, pose_width // 7, str(env), cameras)


def camera_mapping(episodes, requested):
    common_cameras = set.intersection(*(episode.cameras for episode in episodes))
    reserved = set(requested.values())
    mapping = {}
    for output, candidates in CAMERA_CANDIDATES.items():
        camera = requested[output]
        if camera == "none" and output != "head_camera":
            continue
        if camera is None:
            available = common_cameras.difference(reserved, mapping.values())
            camera = next(
                (name for name in candidates if name in available), None
            )
        if camera is None:
            if output == "head_camera":
                raise ValueError(
                    f"Specify --head-camera from the shared RGB cameras: {sorted(common_cameras)}"
                )
            continue
        if camera not in common_cameras:
            missing = next(episode.path for episode in episodes if camera not in episode.cameras)
            raise ValueError(f"{missing}: missing RGB camera {camera!r} for {output}")
        if camera in mapping.values():
            raise ValueError(f"RGB camera {camera!r} was assigned to multiple outputs")
        mapping[output] = camera
    return mapping


def arm_configuration(episodes, order, ranges):
    arm_count = episodes[0].arms
    for episode in episodes:
        if episode.arms != arm_count:
            raise ValueError(f"{episode.path}: expected {arm_count} arms, found {episode.arms}")
    arms = tuple(order.split(",")) if order else (("right",) if arm_count == 1 else ("left", "right"))
    if len(arms) != arm_count:
        raise ValueError(f"--arm-order must list {arm_count} arms for this dataset")

    if not ranges:
        if not all(episode.env.startswith("MujocoUR5e") for episode in episodes):
            raise ValueError("Specify --gripper-range OPEN CLOSED for this robot")
        ranges = [(0.0, 255.0)]
    if len(ranges) == 1:
        ranges = ranges * arm_count
    if len(ranges) != arm_count:
        raise ValueError("Provide one --gripper-range for all arms or one per source arm")
    ranges = np.asarray(ranges, dtype=np.float64)
    if not np.isfinite(ranges).all() or np.any(ranges[:, 0] == ranges[:, 1]):
        raise ValueError("Gripper open and closed values must be finite and distinct")
    return arms, ranges


def read_numeric(h5, key, shape):
    values = np.asarray(dataset(h5, key), dtype=np.float64)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"{h5.filename}: expected finite {key} with shape {shape}, got {values.shape}")
    return values


def read_raw16(h5, prefix, rows, arms, ranges):
    poses = read_numeric(h5, f"{prefix}_eef_pose", (rows, 7 * len(arms)))
    poses = poses.reshape(rows, len(arms), 7)
    grip_key = f"{prefix}_gripper_joint_pos"
    grips = read_numeric(h5, grip_key, (rows, len(arms)))
    quaternions = poses[..., 3:7]
    norms = np.linalg.norm(quaternions, axis=-1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError(f"{h5.filename}: invalid {prefix}_eef_pose quaternion")
    quaternions /= norms
    opened, closed = ranges.T
    grips = np.clip((grips - opened) / (closed - opened), 0.0, 1.0)

    raw = np.zeros((rows, 16), dtype=np.float32)
    raw[:, (3, 11)] = 1.0  # Identity quaternion for an absent arm.
    for index, arm in enumerate(arms):
        offset = ARM_OFFSETS[arm]
        raw[:, offset:offset + 7] = poses[:, index]
        raw[:, offset + 7] = grips[:, index]
    if not np.isfinite(raw).all():
        raise ValueError(f"{h5.filename}: {prefix}_eef_pose is out of float32 range")
    return raw


def resize_rgb(image, size):
    if image.shape[:2] == (size[1], size[0]):
        return image
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def write_camera(path, h5, camera, target, start, rows, size):
    key = camera + RGB_SUFFIX
    if path.is_dir():
        video_path = path / (camera + VIDEO_SUFFIX)
        source = cv2.VideoCapture(str(video_path))
    else:
        source = None
        images = dataset(h5, key)
        if (images.ndim != 4 or images.shape[0] != rows or images.shape[-1] != 3
                or images.dtype != np.uint8 or min(images.shape[1:3]) == 0):
            raise ValueError(
                f"{path}: expected {key} as uint8 RGB with shape ({rows}, H, W, 3), "
                f"got {images.shape} {images.dtype}"
            )

    try:
        if source is not None and not source.isOpened():
            raise ValueError(f"Cannot open RGB video {video_path}")
        for offset in range(0, rows, IMAGE_CHUNK_ROWS):
            stop = min(rows, offset + IMAGE_CHUNK_ROWS)
            if source is None:
                frames = [resize_rgb(image, size) for image in images[offset:stop]]
            else:
                frames = []
                for index in range(offset, stop):
                    ok, frame = source.read()
                    if not ok:
                        raise ValueError(f"{video_path}: decoded {index} frames, expected {rows}")
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(resize_rgb(rgb, size))
            target[start + offset:start + stop] = np.stack(frames)
        if source is not None and source.read()[0]:
            raise ValueError(f"{video_path}: contains more than the expected {rows} frames")
    finally:
        if source is not None:
            source.release()


def convert(args):
    output = args.output
    if output.suffix.lower() != ".zarr":
        raise ValueError("Output path must end in .zarr")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")

    episodes = [inspect_episode(path) for path in episode_paths(args.source)]
    ids = [episode.path.stem for episode in episodes]
    if len(set(ids)) != len(ids):
        raise ValueError("Episode names must be unique within the source directory")
    cameras = camera_mapping(episodes, {name: getattr(args, name) for name in CAMERA_CANDIDATES})
    arms, ranges = arm_configuration(episodes, args.arm_order, args.gripper_range)
    ends = np.cumsum([episode.rows for episode in episodes], dtype=np.int64)
    total = int(ends[-1])
    size = tuple(args.image_size)
    width, height = size
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temp:
        store = Path(temp) / "dataset.zarr"
        root = zarr.open_group(str(store), mode="w", zarr_version=2)
        data = root.create_group("data")
        meta = root.create_group("meta")
        meta["episode_ends"] = ends
        root.attrs.update({
            "episodes": ids,
            "source_format": "RoboManipBaselines",
            "camera_mapping": cameras,
            "source_arm_order": list(arms),
            "gripper_open_closed": ranges.tolist(),
        })
        for name in ("state", "action"):
            data.create_dataset(name, shape=(total, 16), dtype="float32", chunks=(1024, 16))
        data.create_dataset("timestamp", shape=(total,), dtype="float64", chunks=(1024,))
        for name in cameras:
            data.create_dataset(name, shape=(total, height, width, 3), dtype="uint8",
                                chunks=(IMAGE_CHUNK_ROWS, height, width, 3))

        start = 0
        for episode, end in zip(episodes, ends):
            stop = int(end)
            with h5py.File(hdf5_path(episode.path), "r") as h5:
                data["state"][start:stop] = read_raw16(h5, "measured", episode.rows, arms, ranges)
                data["action"][start:stop] = read_raw16(h5, "command", episode.rows, arms, ranges)
                data["timestamp"][start:stop] = read_numeric(h5, "time", (episode.rows,))
                for name, camera in cameras.items():
                    write_camera(episode.path, h5, camera, data[name], start, episode.rows, size)
            start = stop

        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        store.rename(output)
    return len(episodes), total


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("source", type=Path, help="a .rmb or RMB .hdf5 episode, or their parent directory")
    parser.add_argument("output", type=Path, help="new .zarr directory")
    parser.add_argument("--head-camera", help="source RGB camera (auto: head, front, overhead_cam)")
    parser.add_argument("--wrist-1-camera", help="source RGB camera (auto by name, 'none' to omit)")
    parser.add_argument("--wrist-2-camera", help="source RGB camera (auto by name, 'none' to omit)")
    parser.add_argument(
        "--image-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=(320, 240),
        help="output RGB dimensions (default: 320 240)",
    )
    parser.add_argument(
        "--arm-order", choices=("left", "right", "left,right", "right,left"), metavar="ORDER",
        help="source arm order: left, right, left,right, or right,left "
             "(default: right for one arm, left,right for two)",
    )
    parser.add_argument(
        "--gripper-range", type=float, nargs=2, action="append", metavar=("OPEN", "CLOSED"),
        help="raw values for fully open and fully closed, once for all arms or repeated in source order "
             "(default: 0 255 for MuJoCo UR5e). Output is clipped to [0, 1].",
    )
    args = parser.parse_args()
    if min(args.image_size) <= 0 or args.image_size[1] == 3:
        parser.error(
            "--image-size requires positive dimensions and a height other than 3 (reserved for CHW layout)"
        )
    if zarr.__version__.split(".")[0] != "2":
        parser.error("This converter requires Zarr v2. Run it with: uv run scripts/convert_rmb_to_zarr.py")
    try:
        episodes, rows = convert(args)
    except (OSError, ValueError, TypeError, cv2.error) as exc:
        parser.exit(1, f"Conversion failed: {exc}\n")
    print(f"Wrote {episodes} episodes ({rows} frames) to {args.output}")


if __name__ == "__main__":
    main()
