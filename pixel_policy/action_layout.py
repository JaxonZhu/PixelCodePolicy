"""State and action layouts shared by demonstration files and policy manifests."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ActionLayout:
    name: str
    width: int
    quaternions: tuple[slice, ...]
    hand_indices: tuple[int, ...]


RAW16 = ActionLayout("RAW16", 16, (slice(3, 7), slice(11, 15)), (7, 15))
H1_2_RIGHT = ActionLayout("h1_2_right", 13, (slice(3, 7),), tuple(range(7, 13)))


def get_action_layout(metadata):
    """Unmarked datasets and existing policy bundles use the original RAW16 format."""
    name = metadata.get("action_layout", RAW16.name)
    if name == RAW16.name:
        return RAW16
    if name == H1_2_RIGHT.name:
        return H1_2_RIGHT
    raise ValueError(f"Unknown action layout {name!r}")
