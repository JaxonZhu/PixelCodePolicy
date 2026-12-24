"""Run with uv run --with pyarrow==18.1.0 python -m unittest discover -s tests."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import zarr

from pixel_policy.demonstrations import iter_episodes
from scripts import pcp_runtime as rt


class RightHandTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("pyarrow"), "LeRobot conversion requires pyarrow")
    def test_project_urdf_elbow_names_and_wrist_offset(self):
        import pyarrow as pa
        from scripts.convert_h1_2_to_zarr import RIGHT_HAND, right_wrist_and_hand, urdf_chain

        # A simple arm with all translation concentrated in the final two joints.
        joints = [
            ("torso", "0 0 1", 0), ("right_shoulder_pitch", "0 1 0", 0),
            ("right_shoulder_roll", "1 0 0", 0), ("right_shoulder_yaw", "0 0 1", 0),
            ("right_elbow_pitch", "0 1 0", 0), ("right_elbow_roll", "1 0 0", 0),
            ("right_wrist_pitch", "0 1 0", 0.085), ("right_wrist_yaw", "0 0 1", 0.020),
        ]
        parent, xml = "pelvis", []
        for name, axis, x in joints:
            child = f"{name}_link"
            xml.append(f'<joint name="{name}_joint" type="revolute">'
                       f'<parent link="{parent}"/><child link="{child}"/>'
                       f'<origin xyz="{x} 0 0"/><axis xyz="{axis}"/></joint>')
            parent = child
        urdf = '<robot name="h1_2">' + "".join(reversed(xml)) + '</robot>'
        chain, mapping = urdf_chain(urdf)
        self.assertEqual(mapping["RightElbow.q"], "right_elbow_pitch_joint")
        self.assertEqual(mapping["RightWristRoll.q"], "right_elbow_roll_joint")
        names = list(mapping) + list(RIGHT_HAND)
        values = np.zeros((2, len(names)))
        values[1, names.index("RightElbow.q")] = np.pi / 2
        values[1, names.index("RightWristRoll.q")] = np.pi / 2
        poses = right_wrist_and_hand(pa.array(values.tolist()), names, chain)
        np.testing.assert_allclose(poses[0, :7], [0.105, 0, 0, 1, 0, 0, 0], atol=1e-7)
        np.testing.assert_allclose(poses[1, :7], [0, 0, -0.105, 0.5, 0.5, 0.5, -0.5], atol=1e-7)
        with self.assertRaises(ValueError):
            urdf_chain(urdf.replace("right_elbow_roll_joint", "unknown_joint"))

    @unittest.skipUnless(find_spec("pyarrow"), "LeRobot conversion requires pyarrow")
    def test_only_right_channels_are_used(self):
        import pyarrow as pa
        from scripts.convert_h1_2_to_zarr import right_wrist_and_hand

        names = [
            "RightHandThumbRotate.q", "RightHandThumbBend.q", "RightHandIndex.q",
            "RightHandMiddle.q", "RightHandRing.q", "RightHandPinky.q", "WaistYaw.q",
            "RightShoulderPitch.q", "RightShoulderRoll.q", "RightShoulderYaw.q",
            "RightElbow.q", "RightWristRoll.q", "RightWristPitch.q", "RightWristYaw.q",
        ]
        row = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1] + [0.0] * 8
        output = right_wrist_and_hand(pa.array([row]), names)
        self.assertEqual(output.shape, (1, 13))
        np.testing.assert_allclose(output[0, 3:7], [1, 0, 0, 0], atol=1e-7)
        np.testing.assert_allclose(output[0, 7:], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        extra = ["LeftShoulderPitch.q", "LeftHandThumbRotate.q"]
        with_unused = right_wrist_and_hand(pa.array([row + [np.nan, 0.9]]), names + extra)
        np.testing.assert_array_equal(output, with_unused)

    def test_layout_from_zarr_through_runtime(self):
        manifest = {"action_layout": "h1_2_right", "robot_state_mode": "current"}
        rows = np.zeros((16, 13), dtype=np.float32)
        rows[:, 3] = 1
        rows[:, 7:] = np.linspace(0, 1, 6)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "right.zarr"
            root = zarr.open_group(str(path), mode="w")
            root.attrs.update(action_layout="h1_2_right", action_provenance="observation.state[t+1]")
            root["meta/episode_ends"] = np.array([16])
            root["data/action"] = rows
            root["data/state"] = rows
            root["data/head_camera"] = np.zeros((16, 4, 4, 3), dtype=np.uint8)
            episode = next(iter_episodes(path))
            self.assertEqual(episode.action_layout, manifest["action_layout"])
            self.assertEqual(episode.action_provenance, "observation.state[t+1]")
            obs = rt.make_observation(manifest, episode.rgb[0], episode.states[0])
            np.testing.assert_array_equal(obs.robot_state, rows[0])
            np.testing.assert_array_equal(rt.check_actions(episode.actions, manifest=manifest), rows)
            del root.attrs["action_layout"]
            with self.assertRaises(ValueError):
                next(iter_episodes(path))

        for i in range(7, 13):
            broken = rows.copy()
            broken[0, i] = 1.1
            with self.assertRaises(ValueError):
                rt.check_actions(broken, manifest=manifest)
            with self.assertRaises(ValueError):
                rt.prepare_state(broken[0], manifest=manifest)

    def test_legacy_layout_stays_strict(self):
        rows = np.zeros((16, 16))
        rows[:, [3, 11]] = 1
        np.testing.assert_array_equal(rt.check_actions(rows), rows)
        with self.assertRaises(ValueError):
            rt.check_actions(rows, manifest={"action_layout": "h1_2_right"})
        with self.assertRaises(ValueError):
            rt.check_actions(rows[:, :13])
