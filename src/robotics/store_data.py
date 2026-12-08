import csv
from pathlib import Path
from datetime import datetime
import cv2

from vision.cube_angle import cube_angle, angle_to_csv, ANGLE_METHOD

# ------------------------
# Directory configuration
# ------------------------

DATA_DIR = Path(__file__).parent / "grasp_data"
IMAGE_DIR = DATA_DIR / "images"
CSV_FILE = DATA_DIR / "grasps_v2.csv"
# Create directories if they don't exist
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

def upgrade_csv_header(fieldnames):
    """
    If grasps.csv was written with older columns, rewrite it with the new ones so appended
    rows line up. Old rows get empty cells for the new columns (training fills cube_angle in).
    """
    if not (CSV_FILE.exists() and CSV_FILE.stat().st_size > 0):
        return
    with open(CSV_FILE, newline="") as file:
        reader = csv.DictReader(file)
        old_fields = reader.fieldnames
        rows = list(reader)
    if old_fields == fieldnames:
        return
    merged = list(fieldnames) + [f for f in old_fields if f not in fieldnames]
    with open(CSV_FILE, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=merged, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Upgraded {CSV_FILE.name} columns: added {[f for f in fieldnames if f not in old_fields]}")


# a real demo moves at least one joint further than this from the start pose
MIN_DEMO_MOVE_DEG = 1.0


def pose_unchanged(original_positions, joint_positions):
    """True when the final pose is (nearly) the start pose: the old overwrite bug's signature,
    where editing the pose dict in place made original_* a copy of the final pose."""
    if original_positions is joint_positions:
        return True
    return all(abs(joint_positions[j] - original_positions[j]) < MIN_DEMO_MOVE_DEG
               for j in original_positions if j in joint_positions)


def check_csv_writable():
    """Fail BEFORE anything is saved if the CSV is broken, so no image is left without its row."""
    if not CSV_FILE.exists():
        return
    with open(CSV_FILE, newline="") as file:
        for number, line in enumerate(file, start=1):
            if line.startswith(("<<<<<<<", "=======", ">>>>>>>")):
                raise RuntimeError(f"{CSV_FILE.name} line {number} has a git conflict marker; "
                                   f"fix the merge in that file before recording more demos.")


def store_sample(image, bbox, original_positions, joint_positions, success):
    """
    SAVE AN IMAGE AND ITS CORRESPONDING GRASP DATA
    args:
        image: captured image
        bbox: bounding box (x1, y1, x2, y2)
        joint_positions: dictionary of joint names and positions
        success: whether the grasp was successful
    """
    # refuse bad samples before writing anything, so nothing half-saved is left behind
    if pose_unchanged(original_positions, joint_positions):
        raise ValueError("Final pose equals the start pose (the overwrite bug?), not saving this sample.")
    check_csv_writable()

    sample_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    # Save image
    image_filename = f"{sample_id}.jpg"
    image_path = IMAGE_DIR / image_filename

    if not cv2.imwrite(str(image_path), image):
        raise IOError(f"Failed to save image: {image_path}")
    # CSV columns
    fieldnames = [
        "sample_id",
        "image_path",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "cube_angle",
        "cube_angle_method",
        *[f"original_{joint}" for joint in original_positions.keys()],
        *joint_positions.keys(),
        "success"
    ]
    # Construct CSV row
    row = {
        "sample_id": sample_id,
        "image_path": str(image_path.relative_to(DATA_DIR)),
        "bbox_x1": bbox[0],
        "bbox_y1": bbox[1],
        "bbox_x2": bbox[2],
        "bbox_y2": bbox[3],
        # rotation of the cube in the image, YOLO's box can't show it (see vision/cube_angle.py)
        "cube_angle": angle_to_csv(cube_angle(image, bbox)),
        "cube_angle_method": ANGLE_METHOD,
        **{
            f"original_{joint}": position for joint, position in original_positions.items()},
        **joint_positions,
        "success": success
    }

    upgrade_csv_header(fieldnames)

    # Append to CSV, creating it if necessary
    file_exists = CSV_FILE.exists() and CSV_FILE.stat().st_size > 0

    if file_exists:
        # keep the file's own column order (it may have extra columns)
        with open(CSV_FILE, newline="") as file:
            fieldnames = next(csv.reader(file))

    with open(CSV_FILE, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, restval="")

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

    # read it back: the row must really be in the file, with start and final pose both there
    with open(CSV_FILE, newline="") as file:
        saved = [r for r in csv.DictReader(file) if r["sample_id"] == sample_id]
    if len(saved) != 1:
        raise IOError(f"Sample {sample_id} was not found in {CSV_FILE.name} after writing it.")
    rows_total = sum(1 for _ in open(CSV_FILE)) - 1
    print(f"Saved sample {sample_id} -> {CSV_FILE.name} (now {rows_total} rows)")

    return sample_id
