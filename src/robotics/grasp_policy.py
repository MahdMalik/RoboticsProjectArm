# -----------------------
# grasp_policy.py
# Small imitation-learning model: bounding box (+ optional starting joints) -> final grasp joints.
# Train it with train_grasp.py, use it with GraspPolicy.load(...).predict(...)
# -----------------------
import math

import torch
from torch import nn

from torch_device import pick_device

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

DEFAULT_MODEL_PATH = "src/robotics/models/grasp_policy.pt"


# an uncut YOLO box around the cube is this many times taller than wide (median of 62 uncut boxes
# in grasp_data, 10-90% range 0.93-1.18, the same everywhere in the image)
CUBE_BOX_HEIGHT_TO_WIDTH = 1.10


def complete_bbox(bbox, image_width, image_height, ratio=CUBE_BOX_HEIGHT_TO_WIDTH):
    """
    YOLO box of a cube cut off by the frame edge, extended to where the whole cube would be.
    YOLO only boxes what it sees, so a cut off cube gets a box that is too small and whose
    center is shifted inward. The side that is NOT cut still shows the cube's real size, and
    the cube's usual proportions give the missing side (coordinates may go past the frame).
    Boxes that aren't cut, or are cut on two sides (a corner, nothing reliable left), are kept.
    """
    x1, y1, x2, y2 = bbox
    width, height = x2 - x1, y2 - y1
    cut_x = x1 <= 1 or x2 >= image_width - 1
    cut_y = y1 <= 1 or y2 >= image_height - 1
    if cut_x == cut_y:
        return tuple(bbox)
    if cut_x:
        full_width = max(width, height / ratio)
        return (x2 - full_width, y1, x2, y2) if x1 <= 1 else (x1, y1, x1 + full_width, y2)
    full_height = max(height, width * ratio)
    return (x1, y2 - full_height, x2, y2) if y1 <= 1 else (x1, y1, x2, y1 + full_height)


def bbox_features(bbox, image_width, image_height, complete=False):
    """
    Box as center x, center y, width, height, each as a fraction of the image (0 to 1).
    Same information as the corners, but easier to learn from and independent of resolution.
    complete=True first extends boxes of cut off cubes (see complete_bbox).
    """
    if complete:
        bbox = complete_bbox(bbox, image_width, image_height)
    x1, y1, x2, y2 = bbox
    return [
        (x1 + x2) / 2 / image_width,
        (y1 + y2) / 2 / image_height,
        (x2 - x1) / image_width,
        (y2 - y1) / image_height,
    ]


def angle_features(angle):
    """
    Cube rotation (degrees, [-45, 45)) as sin/cos of 4x the angle, so -45 and +45 (the same
    cube pose) land on the same point. Unknown angle is (0, 0), the middle, meaning "no idea".
    """
    if angle is None:
        return [0.0, 0.0]
    radians = math.radians(4 * angle)
    return [math.sin(radians), math.cos(radians)]


class GraspMLP(nn.Module):
    def __init__(self, n_inputs, n_outputs, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_outputs),
        )

    def forward(self, x):
        return self.net(x)


class GraspPolicy:
    """Loads a trained checkpoint and predicts final joint positions in degrees."""

    def __init__(self, checkpoint, device=None):
        self.device = device if device is not None else pick_device("grasp")
        self.config = checkpoint["config"]
        self.use_joint_inputs = checkpoint["use_joint_inputs"]
        self.use_angle = checkpoint.get("use_angle", False)
        # models saved before box completion existed were trained on raw YOLO boxes
        self.complete_boxes = checkpoint.get("complete_boxes", False)
        self.image_size = checkpoint["image_size"]
        # top-down grasps keep some joints at one value, those are stored, not predicted
        self.predicted_joints = checkpoint.get("predicted_joints", JOINTS)
        self.fixed_joints = checkpoint.get("fixed_joints", {})
        # joint -> [min, max] seen in the demos (None for models saved before this was added)
        self.joint_ranges = checkpoint.get("joint_ranges")

        self.model = GraspMLP(
            checkpoint["n_inputs"], len(self.predicted_joints),
            self.config["hidden"], self.config["dropout"],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

        stats = checkpoint["stats"]
        self.x_mean = torch.tensor(stats["x_mean"], device=self.device)
        self.x_std = torch.tensor(stats["x_std"], device=self.device)
        self.y_mean = torch.tensor(stats["y_mean"], device=self.device)
        self.y_std = torch.tensor(stats["y_std"], device=self.device)

    @classmethod
    def load(cls, path=DEFAULT_MODEL_PATH, device=None):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        return cls(checkpoint, device)

    def predict(self, bbox, frame_shape=None, current_joints=None, frame=None, cube_angle=None):
        """
        bbox: (x1, y1, x2, y2) in pixels
        frame_shape: frame.shape, defaults to the image size used in training (taken from frame if given)
        current_joints: dict of joint -> degrees, only needed if the model was trained with them
        frame / cube_angle: for models trained with the cube angle, pass the camera frame (the angle
            is measured from it) or an angle you already measured
        returns: dict of joint -> predicted final position in degrees
        """
        if frame_shape is None and frame is not None:
            frame_shape = frame.shape
        if frame_shape is not None:
            height, width = frame_shape[0], frame_shape[1]
        else:
            width, height = self.image_size

        features = bbox_features(bbox, width, height, complete=self.complete_boxes)
        if self.use_angle:
            if cube_angle is None and frame is not None:
                from vision.cube_angle import cube_angle as measure_angle
                cube_angle = measure_angle(frame, bbox)
            features += angle_features(cube_angle)
        if self.use_joint_inputs:
            if current_joints is None:
                raise ValueError("this model was trained with joint inputs, pass current_joints")
            features += [current_joints[j] for j in JOINTS]

        x = torch.tensor([features], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            y = self.model((x - self.x_mean) / self.x_std) * self.y_std + self.y_mean
        result = dict(self.fixed_joints)
        result.update({joint: float(value) for joint, value in zip(self.predicted_joints, y[0].tolist())})
        return {joint: result[joint] for joint in JOINTS}
