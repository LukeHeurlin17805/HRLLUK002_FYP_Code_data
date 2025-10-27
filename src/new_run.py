#!/usr/bin/env python3

import argparse, csv, platform, socket, getpass

import math

from datetime import datetime, timezone

from pathlib import Path

import yaml

BASE_FRAMES_HEADERS = [
    "timestamp_iso", "frame_idx", "filename",
    "detected", "cx_px", "cy_px", "angle_deg", "width_px",
    "score", "latency_ms",
    "roi", "params_hash", "notes",
]
GROUND_TRUTH_HEADERS = ["gt_x1_mm", "gt_y1_mm", "gt_x2_mm", "gt_y2_mm"]
FRAMES_HEADERS = BASE_FRAMES_HEADERS + GROUND_TRUTH_HEADERS

def _now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

def _slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in (s or ""))

def ask(prompt: str, default=None, validate=None, transform=None):
    while True:
        suffix = f" [{default}]" if default is not None else ""
        val = input(f"{prompt}{suffix}: ").strip()
        if val == "" and default is not None:
            val = default
        if transform:
            try:
                val = transform(val)
            except Exception:
                print("  ? Invalid format. Please try again.")
                continue
        if validate and not validate(val):
            print("  ? Invalid value. Please try again.")
            continue
        return val

def ask_yes_no(prompt: str, default=False):
    d = "y" if default else "n"
    while True:
        val = input(f"{prompt} [y/n] (default {d}): ").strip().lower()
        if val == "": return default
        if val in ("y","yes"): return True
        if val in ("n","no"):  return False
        print("  ? Please answer y or n.")

def parse_resolution(s: str):
    s = s.lower().replace(" ", "")
    if "x" not in s: raise ValueError("Use W x H, e.g. 1296x976")
    w, h = s.split("x", 1)
    w, h = int(w), int(h)
    if w <= 0 or h <= 0: raise ValueError("Resolution must be positive")
    return [w, h]

def ensure_res_list(val):
    # Accept "WxH" string or [W,H] list; always return [int,int]
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return [int(val[0]), int(val[1])]
    if isinstance(val, str):
        return parse_resolution(val)
    # Fallback to ask interactively
    return parse_resolution(ask("Resolution (W x H)", "1296x976"))

def parse_float_or_none(s: str):
    s = str(s).strip()
    if s == "" or s.lower() in ("none", "null"): return None
    return float(s)

def ensure_frames_csv(frames_csv: Path):
    if not frames_csv.exists():
        with frames_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FRAMES_HEADERS)
            writer.writeheader()
        return
    with frames_csv.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        header = reader.fieldnames or []
    if header == FRAMES_HEADERS:
        return
    updated_rows = []
    for row in rows:
        updated_rows.append({key: row.get(key, "") for key in FRAMES_HEADERS})
    with frames_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FRAMES_HEADERS)
        writer.writeheader()
        writer.writerows(updated_rows)

def main():
    p = argparse.ArgumentParser(description="Create a new FYP seam-tracking run folder + meta.yaml (interactive prompts).")
    p.add_argument("--condition_id")
    p.add_argument("--run_id")  # If omitted, we'll prompt (no timestamp).
    p.add_argument("--operator", default="Luke Heurlin")
    p.add_argument("--camera_model", default="OpenMV Cam H7 R2")
    p.add_argument("--lens")
    p.add_argument("--resolution_px", default="640x480")
    p.add_argument("--mount", default="fixed rig")
    p.add_argument("--distance_mm", type=float)
    p.add_argument("--polariser", action="store_true")
    p.add_argument("--exposure_mode")
    p.add_argument("--exposure")
    p.add_argument("--gain")
    p.add_argument("--iso")
    p.add_argument("--shutter_ms")
    p.add_argument("--white_balance")
    p.add_argument("--lighting_type")
    p.add_argument("--lighting_notes")
    p.add_argument("--material")
    p.add_argument("--finish")
    p.add_argument("--joint")
    p.add_argument("--gap_mm", type=float)
    p.add_argument("--calib_file")
    p.add_argument("--params")
    # Optional AprilTag-frame GT seam definition
    p.add_argument("--gt-x1-mm", type=float)
    p.add_argument("--gt-y1-mm", type=float)
    p.add_argument("--gt-x2-mm", type=float)
    p.add_argument("--gt-y2-mm", type=float)
    args = p.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    runs_dir = project_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    # ---- Interactive prompts (use arg value if provided) ----
    condition_id = args.condition_id or ask("Condition ID (e.g., ms_matte_ang_butt_1mm)", "ms_matte_ang_butt_1mm",
                                            validate=lambda s: len(s) > 0)
    operator = args.operator or ask("Operator", getpass.getuser())
    camera_model = args.camera_model or ask("Camera model", "UNKNOWN")
    lens = args.lens or ask("Lens", "UNKNOWN")
    resolution_px = ensure_res_list(args.resolution_px)
    mount = args.mount or ask("Mount", "fixed rig")
    distance_mm = args.distance_mm if args.distance_mm is not None else ask("Camera-to-part distance (mm)", "300", transform=parse_float_or_none)
    polariser = args.polariser or ask_yes_no("Using polariser?", default=False)
    exposure_mode = args.exposure_mode or ask("Exposure mode", "manual")
    exposure = args.exposure or ask("Exposure (vendor/EV) or blank", "")
    gain = args.gain or ask("Gain or blank", "")
    iso = args.iso or ask("ISO or blank", "")
    shutter_ms = args.shutter_ms or ask("Shutter (ms) or blank", "")
    white_balance = args.white_balance or ask("White balance", "fixed")
    lighting_type = args.lighting_type or ask("Lighting type", "angled")
    lighting_notes = args.lighting_notes or ask("Lighting notes", "30-45 deg, no diffuser")
    material = args.material or ask("Workpiece material", "mild steel")
    finish = args.finish or ask("Surface finish", "matte")
    joint = args.joint or ask("Joint type", "butt")
    gap_mm = args.gap_mm if args.gap_mm is not None else ask("Nominal gap (mm)", "1.0", transform=parse_float_or_none)
    # ---- Optional ground-truth seam capture in tag mm ----
    def _ask_gt_point(label: str, default: float) -> float:
        return ask(f"{label} (mm)", str(default), transform=float)
    gt_points = None
    if None not in (args.gt_x1_mm, args.gt_y1_mm, args.gt_x2_mm, args.gt_y2_mm):
        gt_points = {
            "x1": float(args.gt_x1_mm),
            "y1": float(args.gt_y1_mm),
            "x2": float(args.gt_x2_mm),
            "y2": float(args.gt_y2_mm),
        }
    else:
        if ask_yes_no("Do you want to record ground-truth seam endpoints now?", default=True):
            x1 = _ask_gt_point("GT point 1 X", 0.0)
            y1 = _ask_gt_point("GT point 1 Y", 0.0)
            x2 = _ask_gt_point("GT point 2 X", -20.0)
            y2 = _ask_gt_point("GT point 2 Y", 0.0)
            gt_points = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    gt_line = None
    if gt_points is not None:
        dx = gt_points["x2"] - gt_points["x1"]
        dy = gt_points["y2"] - gt_points["y1"]
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            print("  Warning: GT points coincide; skipping gt_line entries.")
        else:
            a = dy
            b = -dx
            c = -(a * gt_points["x1"] + b * gt_points["y1"])
            theta_deg = (math.degrees(math.atan2(dy, dx)) + 360.0) % 180.0
            gt_line = {"a": float(a), "b": float(b), "c": float(c), "theta_deg": float(theta_deg)}
    calib_file = args.calib_file or ask("Calibration file path", "data/calibration/calibration_data.npz")
    params_file = args.params or ask("Params YAML path", "config/params_default.yaml")
    # ==== CHANGED: require a human-chosen run name (no timestamp) ====
    run_id = args.run_id or ask(
        "Run ID (no timestamp; e.g., no_mat_surf_joint_gap)",
        validate=lambda s: len(s.strip()) > 0
    )
    run_id = _slug(run_id)
    # ---- Create structure ----
    run_dir = runs_dir / run_id
    raw_dir = run_dir / "raw"
    overlays_dir = run_dir / "overlays"
    raw_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)
    # Build meta
    meta = {
        "run_id": run_id,
        "timestamp_start": _now_iso(),
        "operator": operator,
        "condition_id": condition_id,
        "hardware": {
            "camera_model": camera_model,
            "lens": lens,
            "resolution_px": resolution_px,
            "mount": mount,
            "distance_mm": distance_mm,
            "polariser": bool(polariser),
        },
        "imaging": {
            "exposure_mode": exposure_mode,
            "exposure": None if exposure == "" else exposure,
            "gain": None if gain == "" else gain,
            "iso": None if iso == "" else iso,
            "shutter_ms": None if shutter_ms == "" else shutter_ms,
            "white_balance": white_balance,
        },
        "lighting": {
            "type": lighting_type,
            "notes": lighting_notes
        },
        "workpiece": {
            "material": material,
            "finish": finish,
            "joint": joint,
            "gap_mm": gap_mm
        },
        "calibration": {"file": str(calib_file)},
        "software": {
            "params_file": str(params_file),
            "host": socket.gethostname(),
            "platform": platform.platform(),
        },
    }
    if gt_points is not None:
        meta.setdefault("inputs", {})["gt_points_mm"] = gt_points
    if gt_line is not None:
        meta["gt_line"] = gt_line
    has_gt = (gt_points is not None) or (gt_line is not None)
    # Write meta.yaml
    with open(run_dir / "meta.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    # Seed frames.csv (if new)
    frames_csv = run_dir / "frames.csv"
    ensure_frames_csv(frames_csv)
    if not has_gt:
        print(f"! No ground-truth seam recorded yet. Add gt_x*_mm columns in {frames_csv} or rerun new_run.py with seam inputs before running local observability.")
    print("\nCreated run:", run_dir)
    print("   Drop images into:", raw_dir)
    print("   Then run:\n   python -m src.run_images --run", run_id)

if __name__ == "__main__":
    main()

