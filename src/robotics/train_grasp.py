# -----------------------
# train_grasp.py
# Trains the grasp policy (grasp_policy.py) from grasp_data/grasps.csv.
#
#   python src/robotics/train_grasp.py                 # everything picked automatically
#   python src/robotics/train_grasp.py --epochs 800    # override any setting
#
# 1. k-fold cross validation: trains k models, each tested on demos it never saw.
#    That is the honest error estimate, and it picks how many epochs to train.
# 2. Trains the final model on all demos for that many epochs and saves it.
# Settings (batch size, epochs, learning rate, regularization) scale with the number of demos.
# -----------------------
import argparse
import csv
import math
import random
import statistics
from pathlib import Path

import torch
from torch import nn

from grasp_policy import JOINTS, GraspMLP, bbox_features, angle_features, complete_bbox, DEFAULT_MODEL_PATH
from torch_device import pick_device

DEFAULT_CSV = "src/robotics/grasp_data/grasps.csv"
# for top-down grasps from the same base pose these joints barely change and do not depend on
# where the box is, so they can be set to their typical (median) value instead of learned:
#   --fixed-joints wrist_roll,gripper     (about 0.6 deg better on the current demos)
# by default every joint is learned, so the model still handles other kinds of grasps
TOP_DOWN_FIXED_JOINTS = "wrist_roll,gripper"
IMAGE_SIZE = (640, 480)  # width, height of the camera frames in the csv
N_BBOX_FEATURES = 4
# with the cube angle on, its two features come right after the box features (build_tensors)
ANGLE_COLUMNS = slice(N_BBOX_FEATURES, N_BBOX_FEATURES + 2)
MANUAL_ANGLE_METHOD = "manual"


# ------------------------------------------------
# DATA
# ------------------------------------------------
def fill_missing_angles(path, rows, fieldnames):
    """
    Demos with no cube_angle yet, or one measured by an older method: measure it from their
    saved image and write it back into the csv, so it only happens once. New demos already
    store it (store_data.py).
    """
    from vision.cube_angle import cube_angle, angle_to_csv, angle_from_csv, ANGLE_METHOD
    import cv2

    # cube_angle_method "manual" = labeled by hand from the image, never re-measured
    todo = [r for r in rows if r.get("cube_angle_method") != MANUAL_ANGLE_METHOD and
            (not angle_from_csv(r.get("cube_angle"))[0] or r.get("cube_angle_method") != ANGLE_METHOD)]
    if not todo:
        return fieldnames
    print(f"Measuring cube angle ({ANGLE_METHOD}) for {len(todo)} demos without a current one...")
    csv_dir = Path(path).parent
    for r in todo:
        image = cv2.imread(str(csv_dir / r["image_path"]))
        bbox = [float(r[f"bbox_{k}"]) for k in ("x1", "y1", "x2", "y2")]
        r["cube_angle"] = angle_to_csv(None if image is None else cube_angle(image, bbox))
        r["cube_angle_method"] = ANGLE_METHOD

    if "cube_angle" not in fieldnames:
        fieldnames = fieldnames[:fieldnames.index("bbox_y2") + 1] + ["cube_angle"] + \
                     fieldnames[fieldnames.index("bbox_y2") + 1:]
    if "cube_angle_method" not in fieldnames:
        at = fieldnames.index("cube_angle") + 1
        fieldnames = fieldnames[:at] + ["cube_angle_method"] + fieldnames[at:]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)
    found = sum(angle_from_csv(r["cube_angle"])[1] is not None for r in todo)
    print(f"  found the cube in {found}/{len(todo)}, saved to {path}")
    return fieldnames


def load_rows(path, include_failures=False, fill_angles=True):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    if fill_angles:
        fill_missing_angles(path, rows, fieldnames)
    # case-insensitive: Excel saves True/False as TRUE/FALSE
    kept = [r for r in rows if include_failures or r["success"].strip().lower() in ("true", "1", "yes")]
    print(f"Loaded {len(rows)} demos, using {len(kept)}"
          f"{'' if include_failures else ' successful ones'}")
    if not kept:
        values = sorted({r["success"] for r in rows})
        raise SystemExit(f"No demos to train on. The success column holds {values}, "
                         "expected True/False (or pass --include-failures).")
    return kept


def joint_inputs_usable(rows):
    """Starting joints only help if they are real starting joints and actually vary."""
    leaked = sum(
        all(float(r[f"original_{j}"]) == float(r[j]) for j in JOINTS) for r in rows
    )
    if leaked > len(rows) / 2:
        return False, (f"{leaked}/{len(rows)} rows have original_* == final pose, so they hold the "
                       "answer, not the starting pose (data_collection bug, fixed for new demos)")
    spread = max(statistics.pstdev(float(r[f"original_{j}"]) for r in rows) for j in JOINTS)
    if spread < 1.0:
        return False, "starting joints barely change between demos, so they carry no information"
    return True, "starting joints vary and differ from the final pose"


def median(values):
    return float(statistics.median(values))


def flag_outliers(rows, joints):
    """Demos far from the rest on some joint (robust z-score > 3.5). Worth a look, maybe a bad demo."""
    flagged = []
    for j in joints:
        values = [float(r[j]) for r in rows]
        mid = median(values)
        mad = median([abs(v - mid) for v in values]) or 1e-6
        for r, v in zip(rows, values):
            if 0.6745 * abs(v - mid) / mad > 3.5:
                flagged.append((r["sample_id"], j, v, mid))
    if flagged:
        print(f"\n{len(flagged)} unusual joint values (kept in training, check these demos):")
        for sample_id, j, v, mid in flagged:
            print(f"  {sample_id}  {j:14s} {v:7.2f}  (typical {mid:.2f})")


def build_tensors(rows, use_joint_inputs, joints, use_angle=False, complete_boxes=False):
    from vision.cube_angle import angle_from_csv
    width, height = IMAGE_SIZE
    xs, ys = [], []
    for r in rows:
        bbox = [float(r[f"bbox_{k}"]) for k in ("x1", "y1", "x2", "y2")]
        features = bbox_features(bbox, width, height, complete=complete_boxes)
        if use_angle:
            features += angle_features(angle_from_csv(r.get("cube_angle"))[1])
        if use_joint_inputs:
            features += [float(r[f"original_{j}"]) for j in JOINTS]
        xs.append(features)
        ys.append([float(r[j]) for j in joints])
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)


def fit_stats(x, y):
    # a constant column gets std 1 so it doesn't blow up
    x_std = x.std(0, unbiased=False)
    y_std = y.std(0, unbiased=False)
    return {
        "x_mean": x.mean(0), "x_std": torch.where(x_std < 1e-6, torch.ones_like(x_std), x_std),
        "y_mean": y.mean(0), "y_std": torch.where(y_std < 1e-6, torch.ones_like(y_std), y_std),
    }


# ------------------------------------------------
# SETTINGS THAT SCALE WITH THE DATA
# ------------------------------------------------
def auto_config(n_train):
    """
    Few demos: small batches, small network, strong regularization.
    More demos: bigger batches and network, less regularization.
    """
    batch = int(min(128, max(8, 2 ** round(math.log2(max(n_train / 8, 1))))))
    steps_per_epoch = math.ceil(n_train / batch)
    max_epochs = int(min(3000, max(200, round(4000 / steps_per_epoch))))
    if n_train < 150:
        hidden, dropout = 32, 0.2
    elif n_train < 1000:
        hidden, dropout = 64, 0.1
    else:
        hidden, dropout = 128, 0.05
    return {
        "batch": batch,
        "max_epochs": max_epochs,
        "patience": max(50, max_epochs // 5),          # early stopping
        "lr": min(3e-3, 1e-3 * math.sqrt(batch / 8)),
        "weight_decay": min(5e-2, max(1e-4, 1e-2 * 100 / n_train)),
        "hidden": hidden,
        "dropout": dropout,
        "bbox_noise": 0.01,  # training jitter on box features, about 6 px, mimics YOLO wobble
        # chance per demo per batch of hiding its cube angle (as if GrabCut failed), so the model
        # also learns what to do when the live pipeline can't measure the angle
        "angle_dropout": 0.25,
    }


# ------------------------------------------------
# TRAINING
# ------------------------------------------------
def mae_degrees(model, x, y, stats):
    model.eval()
    with torch.no_grad():
        pred = model((x - stats["x_mean"]) / stats["x_std"]) * stats["y_std"] + stats["y_mean"]
    return (pred - y).abs().mean(0)


def train_model(x_train, y_train, config, device, x_val=None, y_val=None, epochs=None, seed=0,
                has_angle=False):
    """
    With validation data: early stopping, returns the best epoch.
    Without: trains exactly `epochs` epochs (used for the final model).
    has_angle: x holds the cube angle features (ANGLE_COLUMNS), so angle dropout applies.
    """
    torch.manual_seed(seed)
    stats = fit_stats(x_train, y_train)
    xn = (x_train - stats["x_mean"]) / stats["x_std"]
    yn = (y_train - stats["y_mean"]) / stats["y_std"]
    # noise is set in image fractions, convert to standardized units per box feature
    noise_scale = torch.zeros(x_train.shape[1], device=device)
    noise_scale[:N_BBOX_FEATURES] = config["bbox_noise"] / stats["x_std"][:N_BBOX_FEATURES]
    # angle dropout: "unknown angle" is (0, 0) before standardizing (grasp_policy.angle_features),
    # so that is what a hidden angle has to look like after it too
    angle_dropout = config.get("angle_dropout", 0.0) if has_angle else 0.0
    unknown_angle = (0.0 - stats["x_mean"][ANGLE_COLUMNS]) / stats["x_std"][ANGLE_COLUMNS]

    model = GraspMLP(x_train.shape[1], y_train.shape[1], config["hidden"], config["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    total_epochs = epochs if epochs is not None else config["max_epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)
    loss_fn = nn.MSELoss()  # on standardized joints, so every joint counts the same

    best = {"val": float("inf"), "epoch": 0, "state": None}
    n = x_train.shape[0]
    for epoch in range(1, total_epochs + 1):
        model.train()
        order = torch.randperm(n, device=device)
        for start in range(0, n, config["batch"]):
            idx = order[start:start + config["batch"]]
            xb = xn[idx] + torch.randn_like(xn[idx]) * noise_scale
            if angle_dropout > 0:
                hide = torch.rand(len(idx), 1, device=device) < angle_dropout
                xb[:, ANGLE_COLUMNS] = torch.where(hide, unknown_angle, xb[:, ANGLE_COLUMNS])
            loss = loss_fn(model(xb), yn[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        if x_val is not None:
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model((x_val - stats["x_mean"]) / stats["x_std"]),
                                   (y_val - stats["y_mean"]) / stats["y_std"]).item()
            if val_loss < best["val"]:
                best = {"val": val_loss, "epoch": epoch,
                        "state": {k: v.clone() for k, v in model.state_dict().items()}}
            elif epoch - best["epoch"] >= config["patience"]:
                break

    if x_val is not None:
        model.load_state_dict(best["state"])
    return model, stats, best["epoch"]


def ridge_mae(x_train, y_train, x_val, y_val, alpha=1.0):
    """Plain linear regression baseline, the model has to beat this to be worth it."""
    stats = fit_stats(x_train, y_train)
    xt = (x_train - stats["x_mean"]) / stats["x_std"]
    xt = torch.cat([xt, torch.ones(len(xt), 1, device=xt.device)], 1)
    yt = (y_train - stats["y_mean"]) / stats["y_std"]
    eye = torch.eye(xt.shape[1], device=xt.device)
    eye[-1, -1] = 0  # don't shrink the bias
    w = torch.linalg.solve(xt.T @ xt + alpha * eye, xt.T @ yt)
    xv = (x_val - stats["x_mean"]) / stats["x_std"]
    xv = torch.cat([xv, torch.ones(len(xv), 1, device=xv.device)], 1)
    pred = (xv @ w) * stats["y_std"] + stats["y_mean"]
    return (pred - y_val).abs().mean(0)


def cross_validate(x, y, config, device, folds, seed, fixed_y=None, has_angle=False):
    n = x.shape[0]
    order = list(range(n))
    random.Random(seed).shuffle(order)
    chunks = [order[i::folds] for i in range(folds)]

    results = {"mlp_val": [], "mlp_train": [], "ridge": [], "mean": [], "best_epochs": [], "fixed": []}
    for k, val_idx in enumerate(chunks):
        train_idx = [i for i in order if i not in set(val_idx)]
        xt, yt, xv, yv = x[train_idx], y[train_idx], x[val_idx], y[val_idx]
        model, stats, best_epoch = train_model(xt, yt, config, device, xv, yv, seed=seed + k,
                                               has_angle=has_angle)
        results["mlp_val"].append(mae_degrees(model, xv, yv, stats))
        results["mlp_train"].append(mae_degrees(model, xt, yt, stats))
        results["ridge"].append(ridge_mae(xt, yt, xv, yv))
        results["mean"].append((yt.mean(0) - yv).abs().mean(0))
        results["best_epochs"].append(best_epoch)
        if fixed_y is not None and fixed_y.shape[1] > 0:
            # error from just using the training demos' median for the fixed joints
            results["fixed"].append((fixed_y[train_idx].median(0).values - fixed_y[val_idx]).abs().mean(0))
        print(f"  fold {k + 1}/{folds}: best epoch {best_epoch:4d} | "
              f"val error {results['mlp_val'][-1].mean():.2f} deg | "
              f"train error {results['mlp_train'][-1].mean():.2f} deg")
    return {key: (torch.stack(v).mean(0) if key != "best_epochs" and v else v) for key, v in results.items()}


def report(cv, predicted, fixed):
    print("\nAverage error on held-out demos, degrees (lower is better):")
    print(f"  {'joint':14s} {'model':>7s} {'linear':>7s} {'guess avg':>9s} {'train':>7s}")
    for i, joint in enumerate(predicted):
        print(f"  {joint:14s} {cv['mlp_val'][i]:7.2f} {cv['ridge'][i]:7.2f} "
              f"{cv['mean'][i]:9.2f} {cv['mlp_train'][i]:7.2f}")
    for i, joint in enumerate(fixed):
        print(f"  {joint:14s} {cv['fixed'][i]:7.2f}   (fixed at the typical value)")
    model_err, ridge_err = cv["mlp_val"].mean().item(), cv["ridge"].mean().item()
    mean_err, train_err = cv["mean"].mean().item(), cv["mlp_train"].mean().item()
    print(f"  {'ALL learned':14s} {model_err:7.2f} {ridge_err:7.2f} {mean_err:9.2f} {train_err:7.2f}")

    print()
    if model_err >= mean_err * 0.9:
        print("VERDICT: barely better than always guessing the average pose. Not learning much yet, "
              "more (and more varied) demos needed.")
    elif model_err > ridge_err * 1.05:
        print("VERDICT: a plain linear fit does better than the network. Not enough data for the "
              "network yet, the linear result is the honest ceiling for now.")
    else:
        print("VERDICT: the network beats both baselines.")
    if model_err > 2 * train_err:
        print(f"WARNING: overfitting, held-out error ({model_err:.2f} deg) is more than twice the "
              f"training error ({train_err:.2f} deg).")


# ------------------------------------------------
# MAIN
# ------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train the grasp policy from grasps.csv")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--out", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None, help="cpu or cuda:0, picked automatically if not set")
    parser.add_argument("--include-failures", action="store_true",
                        help="also learn from demos marked unsuccessful (off by default)")
    parser.add_argument("--joint-inputs", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--angle", choices=["auto", "on", "off"], default="on",
                        help="use the cube rotation measured from the image (vision/cube_angle.py) as a "
                             "model input (default on). auto: cross validate with and without it, "
                             "keep it only if it helps")
    parser.add_argument("--complete-boxes", choices=["auto", "on", "off"], default="auto",
                        help="extend YOLO boxes of cubes cut off by the frame edge to the whole cube "
                             "(grasp_policy.complete_bbox). auto: keep it only if it helps")
    parser.add_argument("--fixed-joints", default="",
                        help=f'joints set to their median instead of learned, e.g. "{TOP_DOWN_FIXED_JOINTS}" '
                             'for top-down grasps (default: learn all)')
    for name in ("epochs", "batch", "lr", "weight_decay", "hidden", "dropout", "angle_dropout"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=None,
                            help="override the automatic value")
    args = parser.parse_args()

    device = args.device or pick_device("grasp")
    # angles are always filled into the csv, so they're there once the demos make use of them
    rows = load_rows(args.csv, args.include_failures, fill_angles=True)
    from vision.cube_angle import angle_from_csv
    known = sum(angle_from_csv(r.get("cube_angle"))[1] is not None for r in rows)
    print(f"Cube angle known for {known}/{len(rows)} demos (unknown ones get a neutral value)")

    usable, reason = joint_inputs_usable(rows)
    use_joint_inputs = {"auto": usable, "on": True, "off": False}[args.joint_inputs]
    print(f"Joint inputs: {'ON' if use_joint_inputs else 'OFF'} ({reason})")

    fixed = [j.strip() for j in args.fixed_joints.split(",") if j.strip()]
    unknown = [j for j in fixed if j not in JOINTS]
    if unknown:
        raise SystemExit(f"unknown joints in --fixed-joints: {unknown}")
    predicted = [j for j in JOINTS if j not in fixed]
    fixed_values = {j: median([float(r[j]) for r in rows]) for j in fixed}
    print(f"Learning: {', '.join(predicted)}")
    if fixed:
        print("Fixed (top down): " + ", ".join(f"{j}={v:.2f}" for j, v in fixed_values.items()))
    flag_outliers(rows, JOINTS)

    fixed_y = torch.tensor([[float(r[j]) for j in fixed] for r in rows], dtype=torch.float32).reshape(len(rows), len(fixed))
    y = build_tensors(rows, use_joint_inputs, predicted)[1].to(device)
    fixed_y = fixed_y.to(device)
    inputs = {(complete, angle): build_tensors(rows, use_joint_inputs, predicted, angle, complete)[0].to(device)
              for complete in (False, True) for angle in (False, True)}
    width, height = IMAGE_SIZE
    cut = sum(complete_bbox([float(r[f"bbox_{k}"]) for k in ("x1", "y1", "x2", "y2")], width, height)
              != tuple(float(r[f"bbox_{k}"]) for k in ("x1", "y1", "x2", "y2")) for r in rows)
    print(f"Cube cut off by the frame edge (box can be completed) in {cut}/{len(rows)} demos")
    n = y.shape[0]
    folds = max(2, min(args.folds, n))

    config = auto_config(int(n * (folds - 1) / folds))
    for name in ("batch", "lr", "weight_decay", "hidden", "dropout", "angle_dropout"):
        value = getattr(args, name)
        if value is not None:
            config[name] = int(value) if name in ("batch", "hidden") else value
    if args.epochs is not None:
        config["max_epochs"] = int(args.epochs)
    print(f"Settings for {n} demos: " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                                   for k, v in config.items()))

    def run_cv(complete, angle):
        print(f"\n{folds}-fold cross validation, box completion {'ON' if complete else 'OFF'}, "
              f"cube angle {'ON' if angle else 'OFF'}:")
        return cross_validate(inputs[(complete, angle)], y, config, device, folds, args.seed, fixed_y,
                              has_angle=angle)

    def decide(name, choice, results_off, run_on):
        """auto: keep a feature only if it clearly lowers the held-out error (a tie is noise)."""
        if choice != "auto":
            return choice == "on", (run_on() if choice == "on" else results_off)
        results_on = run_on()
        err_off, err_on = (r["mlp_val"].mean().item() for r in (results_off, results_on))
        keep = err_on < err_off * 0.97
        print(f"\n{name}: held-out error {err_on:.2f} with vs {err_off:.2f} without -> "
              f"{'ON' if keep else 'OFF (not helping with these demos yet)'}")
        return keep, (results_on if keep else results_off)

    cv = run_cv(False, False)
    complete_boxes, cv = decide("Box completion", args.complete_boxes, cv, lambda: run_cv(True, False))
    use_angle, cv = decide("Cube angle", args.angle, cv, lambda: run_cv(complete_boxes, True))
    x = inputs[(complete_boxes, use_angle)]
    report(cv, predicted, fixed)

    final_epochs = int(statistics.median(cv["best_epochs"]))
    print(f"\nTraining final model on all {n} demos for {final_epochs} epochs "
          f"(median best epoch from cross validation)...")
    model, stats, _ = train_model(x, y, config, device, epochs=final_epochs, seed=args.seed,
                                  has_angle=use_angle)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "config": config,
        "stats": {k: v.cpu().tolist() for k, v in stats.items()},
        "use_joint_inputs": use_joint_inputs,
        "use_angle": use_angle,
        "complete_boxes": complete_boxes,
        "n_inputs": x.shape[1],
        "predicted_joints": predicted,
        "fixed_joints": fixed_values,
        "image_size": IMAGE_SIZE,
        "n_samples": n,
        "epochs": final_epochs,
        "cv_error_deg": {j: float(e) for j, e in zip(predicted, cv["mlp_val"])},
        # range each joint had in the demos, inference keeps predictions inside it
        "joint_ranges": {j: [min(float(r[j]) for r in rows), max(float(r[j]) for r in rows)] for j in JOINTS},
    }, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
