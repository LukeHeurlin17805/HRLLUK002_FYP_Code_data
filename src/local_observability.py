#!/usr/bin/env python3
# ===========================================================
#  Local observability profiler anchored to AprilTag ROI
# ===========================================================

# --- auto-venv bootstrap (Windows-friendly) ---
import os, sys
from pathlib import Path

def _reexec_in_venv_if_found():
    proj_root = Path(__file__).resolve().parents[1]
    venv_py = proj_root / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        exe = Path(sys.executable).resolve()
        if venv_py.resolve() != exe and os.environ.get("FYP_SKIP_VENV_REEXEC") != "1":
            os.environ["FYP_SKIP_VENV_REEXEC"] = "1"
            os.execv(str(venv_py), [str(venv_py), *sys.argv])

_reexec_in_venv_if_found()
# --- end auto-venv bootstrap ---

import argparse
import csv
import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import yaml  # type: ignore
except Exception:
    yaml = None

from process_image import (
    safe_imread,
    safe_undistort,
    detect_tags,
    homography_px_to_tagmm,
    apply_H,
)

PROFILE_STEP_MIN_MM = 0.05
PROFILE_STEP_MAX_MM = 0.10
TAG_MARGIN_MM = 3.0
MIN_PROFILE_SAMPLES = 9
SUPPORTED_IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evaluate local seam observability within an AprilTag anchored corridor."
    )
    ap.add_argument("--run-id", required=True, help="Run folder under runs/")
    ap.add_argument(
        "--corridors-mm",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0],
        help="Half-widths (mm) of the evaluation corridor (±C).",
    )
    ap.add_argument(
        "--samples-per-line",
        type=int,
        default=10,
        help="Number of sample normals per frame (overrides --step-v-mm if set).",
    )
    ap.add_argument(
        "--step-v-mm",
        type=float,
        default=None,
        help="Fixed spacing (mm) along the seam between sample normals.",
    )
    ap.add_argument(
        "--profile-halfwidth-mm",
        type=float,
        default=3.0,
        help="Half-length (mm) of each cross-seam intensity profile.",
    )
    ap.add_argument(
        "--gauss-sigma-px",
        type=float,
        default=1.0,
        help="Optional 1D Gaussian sigma in pixels applied to the sampled profile (0 disables).",
    )
    ap.add_argument(
        "--min-contrast",
        type=float,
        default=0.05,
        help="Minimum Weber contrast required for a valid detection.",
    )
    ap.add_argument(
        "--min-grad",
        type=float,
        default=10.0,
        help="Minimum gradient magnitude (intensity / px) required for a valid detection.",
    )
    ap.add_argument(
        "--family",
        default="tag36h11",
        help="AprilTag family to search for (default: tag36h11).",
    )
    ap.add_argument(
        "--prefer-tag-id",
        type=int,
        default=None,
        help="Prefer AprilTag with this ID if multiple are present.",
    )
    ap.add_argument(
        "--tag-size-mm",
        type=float,
        default=None,
        help="AprilTag outer square size (mm). If omitted, infer from frames.csv and detections when possible.",
    )
    ap.add_argument(
        "--show",
        type=int,
        choices=[0, 1],
        default=0,
        help="If 1, show debug overlays (cv2.imshow).",
    )
    return ap.parse_args()


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    as_str = str(value).strip()
    if not as_str:
        return None
    try:
        return float(as_str)
    except ValueError:
        return None


def safe_yaml_load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return {}
    if yaml is None:
        raise RuntimeError(
            f"PyYAML not available to parse {path}. Install it with 'pip install pyyaml'."
        )
    return yaml.safe_load(text)


def load_frames_table(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return [row for row in reader]


def infer_prefer_tag_id(rows: Sequence[Dict[str, str]]) -> Optional[int]:
    counts: Dict[int, int] = {}
    for row in rows:
        tag_val = parse_float(row.get("tag_id"))
        if tag_val is None:
            continue
        tid = int(round(tag_val))
        counts[tid] = counts.get(tid, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def estimate_px_per_mm(rows: Sequence[Dict[str, str]]) -> Optional[float]:
    for row in rows:
        w_px = parse_float(row.get("width_px"))
        w_mm = parse_float(row.get("width_mm"))
        if w_px and w_mm and w_px > 0 and w_mm > 0:
            return w_px / w_mm
    return None


def extract_gt_map(rows: Sequence[Dict[str, str]]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    if not rows:
        return {}
    required = {"gt_x1_mm", "gt_y1_mm", "gt_x2_mm", "gt_y2_mm"}
    if not required.issubset(rows[0].keys()):
        return {}
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for row in rows:
        name = (row.get("filename") or "").strip()
        if not name:
            continue
        x1 = parse_float(row.get("gt_x1_mm"))
        y1 = parse_float(row.get("gt_y1_mm"))
        x2 = parse_float(row.get("gt_x2_mm"))
        y2 = parse_float(row.get("gt_y2_mm"))
        if None in (x1, y1, x2, y2):
            continue
        out[name] = (
            np.array([x1, y1], dtype=float),
            np.array([x2, y2], dtype=float),
        )
    return out


def _abc_from_points(x1, y1, x2, y2, normalize=True):
    dx, dy = x2 - x1, y2 - y1
    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
        return None
    a, b = dy, -dx
    c = -(a*x1 + b*y1)
    if normalize:
        n = math.hypot(a, b)
        if n > 0:
            a, b, c = a/n, b/n, c/n
    return (a, b, c)


def extract_default_gt(
    meta: Optional[Dict[str, Any]],
    override: Optional[Dict[str, Any]] = None,
    prefer: str = "auto",  # "auto", "override", "meta_points", "meta_line"
    normalize_line: bool = True,
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], Optional[Tuple[float, float, float]]]:
    """
    Returns (gt_points, gt_line). If override is provided, it takes precedence.
    prefer="auto": priority = override > meta points > meta line.
    """

    # ---- 1) Try override first (if requested) ----
    if override and override.get("mode"):
        mode = override["mode"]
        if mode == "points" and "points" in override:
            p = override["points"]
            x1, y1, x2, y2 = p["x1"], p["y1"], p["x2"], p["y2"]
            gt_points = (np.array([x1, y1], float), np.array([x2, y2], float))
            gt_line = _abc_from_points(x1, y1, x2, y2, normalize=normalize_line)
            return gt_points, gt_line
        elif mode == "line" and "line" in override:
            gl = override["line"]
            a, b, c = float(gl["a"]), float(gl["b"]), float(gl["c"])
            if normalize_line:
                n = (a*a + b*b) ** 0.5
                if n > 0:
                    a, b, c = a/n, b/n, c/n
            return None, (a, b, c)
        elif mode is None:
            pass  # fall through to meta

    # ---- 2) Otherwise, load from meta (original behavior) ----
    gt_points = None
    gt_line = None

    if meta:
        try:
            inputs = meta.get("inputs", {})
            if isinstance(inputs, dict) and "gt_points_mm" in inputs:
                pts = inputs["gt_points_mm"]
                x1 = parse_float(pts.get("x1"))
                y1 = parse_float(pts.get("y1"))
                x2 = parse_float(pts.get("x2"))
                y2 = parse_float(pts.get("y2"))
                if None not in (x1, y1, x2, y2):
                    gt_points = (np.array([x1, y1], float), np.array([x2, y2], float))
        except Exception:
            gt_points = None

        try:
            if "gt_line" in meta and isinstance(meta["gt_line"], dict):
                gl = meta["gt_line"]
                a = parse_float(gl.get("a"))
                b = parse_float(gl.get("b"))
                c = parse_float(gl.get("c"))
                if None not in (a, b, c):
                    a, b, c = float(a), float(b), float(c)
                    if normalize_line:
                        n = (a*a + b*b) ** 0.5
                        if n > 0:
                            a, b, c = a/n, b/n, c/n
                    gt_line = (a, b, c)
        except Exception:
            gt_line = None

    # prefer resolution for meta (if both present)
    if prefer == "meta_points" and gt_points is not None:
        return gt_points, _abc_from_points(*gt_points[0], *gt_points[1], normalize=normalize_line)
    if prefer == "meta_line" and gt_line is not None:
        return None, gt_line

    # default: points > line
    if gt_points is not None:
        return gt_points, _abc_from_points(gt_points[0][0], gt_points[0][1], gt_points[1][0], gt_points[1][1], normalize=normalize_line)
    return None, gt_line


def determine_calibration(meta: Optional[Dict[str, Any]], project_root: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Tuple[int, int]]]:
    calib_file = None
    if meta:
        calib_info = meta.get("calibration")
        if isinstance(calib_info, dict):
            calib_file = calib_info.get("file") or calib_info.get("path")
    calib_path: Optional[Path]
    if calib_file:
        cp = Path(calib_file)
        if not cp.exists():
            cp = project_root / calib_file
        calib_path = cp if cp.exists() else None
    else:
        default_candidate = project_root / "data" / "calibration" / "calibration_data.npz"
        calib_path = default_candidate if default_candidate.exists() else None
    if calib_path and calib_path.exists():
        cal = np.load(str(calib_path))
        K = cal.get("K")
        dist = cal.get("dist")
        size = cal.get("img_size")
        calib_size = tuple(int(x) for x in size) if size is not None else None
        return K, dist, calib_size
    return None, None, None


def choose_profile_step_mm(profile_halfwidth_mm: float) -> float:
    if profile_halfwidth_mm <= 0:
        return PROFILE_STEP_MAX_MM
    span_based = profile_halfwidth_mm / 60.0
    step = max(PROFILE_STEP_MIN_MM, min(PROFILE_STEP_MAX_MM, span_based))
    return float(step)


def unit_vec(vec: np.ndarray) -> np.ndarray:
    v = np.array(vec, dtype=float).reshape(2)
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.zeros(2, dtype=float)
    return v / n


def clip_line_to_tag(point_mm: np.ndarray, direction_mm: np.ndarray, tag_size_mm: float, margin_mm: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    v = unit_vec(direction_mm)
    if np.linalg.norm(v) < 1e-8:
        return None
    min_val = max(0.0, margin_mm)
    max_val = max(tag_size_mm - margin_mm, min_val + 1e-6)
    p_ref = np.array(point_mm, dtype=float).reshape(2)
    t_min = -1e9
    t_max = 1e9
    for axis in (0, 1):
        comp = v[axis]
        if abs(comp) < 1e-9:
            if not (min_val <= p_ref[axis] <= max_val):
                return None
            continue
        t1 = (min_val - p_ref[axis]) / comp
        t2 = (max_val - p_ref[axis]) / comp
        t_axis_min = min(t1, t2)
        t_axis_max = max(t1, t2)
        t_min = max(t_min, t_axis_min)
        t_max = min(t_max, t_axis_max)
        if t_min > t_max:
            return None
    start = p_ref + t_min * v
    end = p_ref + t_max * v
    return start, end


def segment_from_line(a: float, b: float, c: float, tag_size_mm: float, margin_mm: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    direction = np.array([-b, a], dtype=float)
    if np.linalg.norm(direction) < 1e-8:
        return None
    center = np.array([tag_size_mm * 0.5, tag_size_mm * 0.5], dtype=float)
    normal = np.array([a, b], dtype=float)
    norm_sq = float(np.dot(normal, normal))
    if norm_sq < 1e-12:
        return None
    dist = (a * center[0] + b * center[1] + c) / norm_sq
    on_line = center - dist * normal
    clipped = clip_line_to_tag(on_line, direction, tag_size_mm, margin_mm)
    if clipped is not None:
        return clipped
    if abs(b) > 1e-9:
        point = np.array([0.5 * tag_size_mm, (-c - a * (0.5 * tag_size_mm)) / b], dtype=float)
        clipped = clip_line_to_tag(point, direction, tag_size_mm, margin_mm)
        if clipped is not None:
            return clipped
    if abs(a) > 1e-9:
        point = np.array([(-c - b * (0.5 * tag_size_mm)) / a, 0.5 * tag_size_mm], dtype=float)
        clipped = clip_line_to_tag(point, direction, tag_size_mm, margin_mm)
        if clipped is not None:
            return clipped
    return None


def clip_segment_to_tag(segment: Tuple[np.ndarray, np.ndarray], tag_size_mm: float, margin_mm: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    start, end = segment
    midpoint = 0.5 * (start + end)
    direction = end - start
    return clip_line_to_tag(midpoint, direction, tag_size_mm, margin_mm)


def get_gt_segment_mm(
    frame_name: str,
    per_frame_gt: Dict[str, Tuple[np.ndarray, np.ndarray]],
    default_points: Optional[Tuple[np.ndarray, np.ndarray]],
    default_line: Optional[Tuple[float, float, float]],
    tag_size_mm: float,
    margin_mm: float,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if frame_name in per_frame_gt:
        seg = per_frame_gt[frame_name]
        clipped = clip_segment_to_tag(seg, tag_size_mm, margin_mm)
        return clipped or seg
    if default_points is not None:
        clipped = clip_segment_to_tag(default_points, tag_size_mm, margin_mm)
        return clipped or default_points
    if default_line is not None:
        segment = segment_from_line(*default_line, tag_size_mm=tag_size_mm, margin_mm=margin_mm)
        return segment
    return None

def generate_sample_positions(
    segment: Tuple[np.ndarray, np.ndarray],
    profile_halfwidth_mm: float,
    samples_per_line: Optional[int],
    step_v_mm: Optional[float],
) -> List[Tuple[np.ndarray, float]]:
    start, end = segment
    tangent_vec = end - start
    length_total = float(np.linalg.norm(tangent_vec))
    if length_total < 1e-6:
        return []
    tangent_unit = tangent_vec / length_total
    shrink = min(profile_halfwidth_mm * 1.1, length_total * 0.25)
    if shrink > 0 and length_total > 2 * shrink:
        start = start + tangent_unit * shrink
        end = end - tangent_unit * shrink
        tangent_vec = end - start
        length = float(np.linalg.norm(tangent_vec))
        if length < 1e-6:
            return []
        tangent_unit = tangent_vec / length
    else:
        length = length_total
    if samples_per_line and samples_per_line > 0:
        spacing = length / max(samples_per_line, 1)
        offsets = (np.arange(samples_per_line, dtype=float) + 0.5) * spacing
    elif step_v_mm and step_v_mm > 0:
        first = min(step_v_mm * 0.5, length * 0.5)
        offsets = np.arange(first, length, step_v_mm, dtype=float)
        if offsets.size == 0:
            offsets = np.array([length * 0.5])
    else:
        offsets = np.array([length * 0.5])
    positions: List[Tuple[np.ndarray, float]] = []
    for off in offsets:
        point = start + tangent_unit * off
        positions.append((point, float(off)))
    return positions


def bilinear_sample(gray: np.ndarray, x: float, y: float) -> float:
    h, w = gray.shape
    if x < 0 or x >= w - 1 or y < 0 or y >= h - 1:
        return float("nan")
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    dx = x - x0
    dy = y - y0
    v00 = gray[y0, x0]
    v10 = gray[y0, x1]
    v01 = gray[y1, x0]
    v11 = gray[y1, x1]
    return float(
        (1 - dx) * (1 - dy) * v00
        + dx * (1 - dy) * v10
        + (1 - dx) * dy * v01
        + dx * dy * v11
    )


def sample_normal_profile(
    gray: np.ndarray,
    H_tag2px: np.ndarray,
    center_mm: np.ndarray,
    normal_mm: np.ndarray,
    profile_halfwidth_mm: float,
    step_mm: float,
    gauss_sigma_px: float,
) -> Optional[Dict[str, Any]]:
    if step_mm <= 0:
        step_mm = PROFILE_STEP_MIN_MM
    distances_mm = np.arange(-profile_halfwidth_mm, profile_halfwidth_mm + step_mm * 0.5, step_mm, dtype=float)
    points_mm = center_mm[None, :] + distances_mm[:, None] * normal_mm[None, :]
    pts_px = apply_H(H_tag2px, points_mm.astype(np.float64))
    gray_f = gray.astype(np.float32, copy=False)
    samples = np.array([bilinear_sample(gray_f, px[0], px[1]) for px in pts_px], dtype=np.float32)
    if samples.size < MIN_PROFILE_SAMPLES or not np.all(np.isfinite(samples)):
        return None
    diffs_px = np.diff(pts_px, axis=0)
    seg_len_px = np.linalg.norm(diffs_px, axis=1)
    valid_seg = seg_len_px[seg_len_px > 1e-6]
    if not valid_seg.size:
        seg_len_px = np.full_like(seg_len_px, 1.0)
    else:
        seg_len_px[seg_len_px <= 1e-6] = float(np.median(valid_seg))
    s_px = np.concatenate(([0.0], np.cumsum(seg_len_px)))
    profile = samples.astype(np.float32)
    local_step_px = float(np.median(seg_len_px)) if seg_len_px.size else 1.0
    if gauss_sigma_px and gauss_sigma_px > 0 and profile.size > 3:
        sigma_samples = gauss_sigma_px / max(local_step_px, 1e-6)
        profile = cv2.GaussianBlur(profile.reshape(1, -1), (0, 0), sigmaX=sigma_samples).reshape(-1)
    else:
        sigma_samples = 0.0
    return {
        "dist_mm": distances_mm,
        "profile": profile.astype(np.float32),
        "pts_px": pts_px,
        "s_px": s_px,
        "step_mm": step_mm,
        "sigma_px": sigma_samples,
    }


def compute_weber_contrast(dist_mm: np.ndarray, profile: np.ndarray, center_index: int, corridor_mm: float) -> Tuple[float, float]:
    center_mm = float(dist_mm[center_index])
    center_val = float(profile[center_index])
    shoulder_inner = corridor_mm * 0.25
    shoulder_outer = max(corridor_mm * 0.85, shoulder_inner + 0.1)
    left_mask = np.logical_and(dist_mm <= center_mm - max(0.1, shoulder_inner), dist_mm >= center_mm - shoulder_outer)
    right_mask = np.logical_and(dist_mm >= center_mm + max(0.1, shoulder_inner), dist_mm <= center_mm + shoulder_outer)
    shoulders: List[float] = []
    if np.any(left_mask):
        shoulders.append(float(np.mean(profile[left_mask])))
    if np.any(right_mask):
        shoulders.append(float(np.mean(profile[right_mask])))
    if shoulders:
        shoulder_mean = float(np.mean(shoulders))
        contrast = (shoulder_mean - center_val) / max(abs(shoulder_mean), 1e-6)
    else:
        shoulder_mean = float("nan")
        contrast = float("nan")
    return contrast, shoulder_mean


def detect_seam_center_from_profile(
    dist_mm: np.ndarray,
    profile: np.ndarray,
    s_px: np.ndarray,
    corridor_mm: float,
) -> Optional[Dict[str, Any]]:
    mask = np.abs(dist_mm) <= corridor_mm + 1e-6
    corridor_idx = np.where(mask)[0]
    if corridor_idx.size < 3:
        return None
    profile_corridor = profile[corridor_idx]
    idx_min_rel = int(np.argmin(profile_corridor))
    center_index = int(corridor_idx[idx_min_rel])
    grad_px = np.gradient(profile, s_px, edge_order=2)
    if not np.all(np.isfinite(grad_px)):
        return None
    abs_grad = np.abs(grad_px)
    peak_grad = float(np.max(abs_grad[corridor_idx])) if corridor_idx.size else 0.0
    contrast, shoulder_mean = compute_weber_contrast(dist_mm, profile, center_index, corridor_mm)
    used_method = "valley"
    if not np.isfinite(contrast):
        left_candidates = corridor_idx[dist_mm[corridor_idx] < dist_mm[center_index]]
        right_candidates = corridor_idx[dist_mm[corridor_idx] > dist_mm[center_index]]
        if left_candidates.size and right_candidates.size:
            left_idx = int(left_candidates[np.argmax(abs_grad[left_candidates])])
            right_idx = int(right_candidates[np.argmax(abs_grad[right_candidates])])
            center_mm_est = 0.5 * (dist_mm[left_idx] + dist_mm[right_idx])
            center_index = int(np.argmin(np.abs(dist_mm - center_mm_est)))
            contrast, shoulder_mean = compute_weber_contrast(dist_mm, profile, center_index, corridor_mm)
            used_method = "edge_midpoint"
    center_mm = float(dist_mm[center_index])
    center_val = float(profile[center_index])
    central_mask = np.abs(dist_mm - center_mm) <= max(corridor_mm * 0.5, 0.5)
    central_grads = abs_grad[central_mask]
    noise_mask = np.abs(dist_mm) >= corridor_mm * 1.2
    noise_grads = abs_grad[noise_mask]
    if noise_grads.size < 6:
        noise_grads = abs_grad[np.logical_not(central_mask)]
    if central_grads.size:
        central_med = float(np.median(central_grads))
    else:
        central_med = float("nan")
    if noise_grads.size:
        noise_med = float(np.median(noise_grads))
        noise_mad = float(np.median(np.abs(noise_grads - noise_med)))
    else:
        noise_mad = float("nan")
    if noise_mad and noise_mad > 1e-6:
        grad_snr = central_med / noise_mad
    elif central_grads.size:
        grad_snr = float("inf")
    else:
        grad_snr = float("nan")
    peak_idx = int(np.argmax(abs_grad)) if abs_grad.size else center_index
    slope = float(grad_px[peak_idx]) if abs_grad.size else 0.0
    if abs(slope) > 1e-6:
        edge_sigma_px = 1.0 / (abs(slope) * math.sqrt(2.0 * math.pi))
        mtf50 = 0.44 / edge_sigma_px if edge_sigma_px > 1e-6 else float("inf")
    else:
        edge_sigma_px = float("nan")
        mtf50 = float("nan")
    return {
        "center_mm": center_mm,
        "center_index": center_index,
        "center_value": center_val,
        "contrast": contrast,
        "shoulder_mean": shoulder_mean,
        "peak_grad": peak_grad,
        "grad_snr": grad_snr,
        "edge_sigma_px": edge_sigma_px,
        "mtf50_proxy": mtf50,
        "method": used_method,
    }

def csv_value(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return ""
    return val


def write_profiles_csv(path: Path, records: List[Dict[str, Any]]) -> None:
    fieldnames = [
        "filename",
        "corridor_mm",
        "v_mm",
        "center_mm",
        "bias_mm",
        "success",
        "weber_contrast",
        "grad_peak",
        "grad_snr",
        "edge_sigma_px",
        "mtf50_proxy",
        "profile_step_mm",
        "samples",
        "gauss_sigma_px",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            row = {key: csv_value(rec.get(key)) for key in fieldnames}
            writer.writerow(row)


def write_summary_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fieldnames = [
        "filename",
        "corridor_mm",
        "n_samples",
        "success_rate",
        "bias_mm_median",
        "bias_mm_mean",
        "bias_mm_std",
        "weber_contrast_median",
        "grad_peak_median",
        "mtf50_proxy_median",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: csv_value(row.get(k)) for k in fieldnames})


def write_condition_summary_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fieldnames = [
        "corridor_mm",
        "n_images",
        "n_samples_total",
        "success_rate",
        "bias_mm_median",
        "bias_mm_mean",
        "bias_mm_std",
        "weber_contrast_median",
        "grad_peak_median",
        "mtf50_proxy_median",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: csv_value(row.get(k)) for k in fieldnames})


def format_corridor_label(c: float) -> str:
    if abs(c - round(c)) < 1e-6:
        return f"{int(round(c))}"
    return f"{c:.2f}".rstrip("0").rstrip(".")


def save_overlay(
    base_img: np.ndarray,
    out_path: Path,
    tag_corners: Optional[np.ndarray],
    gt_segment_px: Optional[np.ndarray],
    corridor_lines_px: List[Tuple[np.ndarray, np.ndarray]],
    normal_ticks_px: List[Tuple[np.ndarray, np.ndarray]],
    centers_px: List[np.ndarray],
    show: bool,
) -> None:
    overlay = base_img.copy()
    if tag_corners is not None:
        poly = tag_corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [poly], True, (255, 0, 0), 2, cv2.LINE_AA)
    if gt_segment_px is not None:
        p0, p1 = gt_segment_px
        cv2.line(overlay, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), (255, 255, 255), 2, cv2.LINE_AA)
    for line in corridor_lines_px:
        p0, p1 = line
        cv2.line(overlay, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), (0, 200, 0), 1, cv2.LINE_AA)
    for tick in normal_ticks_px:
        p0, p1 = tick
        cv2.line(overlay, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), (0, 255, 255), 1, cv2.LINE_AA)
    for pt in centers_px:
        cv2.circle(overlay, tuple(np.round(pt).astype(int)), 4, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), overlay)
    if show:
        window = "local_obs"
        cv2.imshow(window, overlay)
        cv2.waitKey(1)


def make_histogram(biases: List[float], corridor: float, out_dir: Path) -> None:
    if not biases:
        return
    bins = min(40, max(10, int(math.sqrt(len(biases)))))
    plt.figure(figsize=(6, 4))
    plt.hist(biases, bins=bins, color="#4f6bed", edgecolor="black", alpha=0.7)
    plt.title(f"Bias Histogram (±{corridor} mm corridor)")
    plt.xlabel("Bias (mm)")
    plt.ylabel("Count")
    plt.grid(True, axis="y", alpha=0.3)
    out_path = out_dir / f"hist_bias_{format_corridor_label(corridor)}mm.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def make_precision_plot(summary_rows: List[Dict[str, Any]], out_dir: Path) -> None:
    if not summary_rows:
        return
    by_corridor: Dict[float, List[float]] = defaultdict(list)
    for row in summary_rows:
        c = row["corridor_mm"]
        std = row.get("bias_mm_std")
        if isinstance(std, (int, float)) and not math.isnan(std):
            by_corridor[c].append(float(std))
    if not by_corridor:
        return
    corridors = sorted(by_corridor.keys())
    std_vals = [float(np.mean(by_corridor[c])) for c in corridors]
    plt.figure(figsize=(6, 4))
    plt.plot(corridors, std_vals, marker="o", color="#ff8c00")
    plt.title("Precision vs Corridor Half-width")
    plt.xlabel("Corridor half-width (mm)")
    plt.ylabel("Bias std dev (mm)")
    plt.grid(True, alpha=0.3)
    out_path = out_dir / "precision_vs_corridor.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def make_success_plot(condition_rows: List[Dict[str, Any]], out_dir: Path) -> None:
    if not condition_rows:
        return
    corridors = [row["corridor_mm"] for row in condition_rows]
    rates = [row.get("success_rate", 0.0) for row in condition_rows]
    plt.figure(figsize=(6, 4))
    plt.plot(corridors, rates, marker="s", color="#2ca02c")
    plt.ylim(0, 1.05)
    plt.title("Detection Success vs Corridor")
    plt.xlabel("Corridor half-width (mm)")
    plt.ylabel("Success rate")
    plt.grid(True, alpha=0.3)
    out_path = out_dir / "success_vs_corridor.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def make_bias_boxplot_if_possible(condition_stats: Dict[float, Dict[str, Any]], meta: Optional[Dict[str, Any]], out_dir: Path) -> None:
    label_parts: List[str] = []
    if meta:
        workpiece = meta.get("workpiece", {})
        lighting = meta.get("lighting", {})
        material = (workpiece or {}).get("material")
        finish = (workpiece or {}).get("finish")
        lighting_type = (lighting or {}).get("type")
        for part in (material, finish, lighting_type):
            if part:
                label_parts.append(str(part))
    base_label = " / ".join(label_parts) if label_parts else "condition"
    data = []
    labels = []
    for corridor, stats in sorted(condition_stats.items()):
        biases = stats.get("biases", [])
        if biases:
            data.append(biases)
            labels.append(f"{base_label} (±{format_corridor_label(corridor)} mm)")
    if not data:
        return
    plt.figure(figsize=(max(6, 1.5 * len(data)), 4))
    plt.boxplot(data, labels=labels, vert=True, patch_artist=True)
    plt.ylabel("Bias (mm)")
    plt.title("Bias Distribution by Condition/Lighting (per corridor)")
    plt.xticks(rotation=20, ha="right")
    plt.grid(True, axis="y", alpha=0.3)
    out_path = out_dir / "bias_boxplot_by_material.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def detect_tag_and_homography(
    gray: np.ndarray,
    family: str,
    prefer_id: Optional[int],
    px_per_mm_hint: Optional[float],
    tag_size_hint: Optional[float],
) -> Optional[Dict[str, Any]]:
    tags = detect_tags(gray, family)
    if not tags:
        return None
    tag = None
    if prefer_id is not None:
        for t in tags:
            if t.get("id") == prefer_id:
                tag = t
                break
    tag = tag or tags[0]
    corners = np.array(tag["corners"], dtype=np.float64)
    edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    edge_px_mean = float(np.mean(edges))
    if tag_size_hint:
        tag_size_mm = float(tag_size_hint)
        px_per_mm = edge_px_mean / tag_size_mm
    elif px_per_mm_hint:
        px_per_mm = float(px_per_mm_hint)
        tag_size_mm = edge_px_mean / px_per_mm
    else:
        tag_size_mm = None
        px_per_mm = None
    H_px2tag = None
    H_tag2px = None
    if tag_size_mm is not None:
        H_px2tag = homography_px_to_tagmm(corners.astype(np.float32), float(tag_size_mm))
        H_tag2px = np.linalg.inv(H_px2tag)
    return {
        "tag": tag,
        "corners": corners,
        "edge_px_mean": edge_px_mean,
        "tag_size_mm": tag_size_mm,
        "px_per_mm": px_per_mm,
        "H_px2tag": H_px2tag,
        "H_tag2px": H_tag2px,
    }

def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    run_dir = project_root / "runs" / args.run_id
    if not run_dir.exists():
        print(f"ERROR: Run directory not found: {run_dir}")
        sys.exit(1)

    local_obs_dir = run_dir / "local_obs"
    overlays_dir = local_obs_dir / "overlays"
    plots_dir = local_obs_dir / "plots"
    for d in (local_obs_dir, overlays_dir, plots_dir):
        ensure_dir(d)

    frames_rows = load_frames_table(run_dir / "frames.csv")
    per_frame_gt = extract_gt_map(frames_rows)
    px_per_mm_hint = estimate_px_per_mm(frames_rows)
    meta = safe_yaml_load(run_dir / "meta.yaml")
    gt_points, gt_line = extract_default_gt(meta, override=GT_OVERRIDE, prefer="override")


    if gt_points is None and gt_line is None and not per_frame_gt:
        print("ERROR: No ground-truth line found. Add gt_x*_mm columns to CLI or gt_points_mm to meta.yaml.")
        sys.exit(1)

    prefer_tag_id = args.prefer_tag_id or infer_prefer_tag_id(frames_rows)
    K, dist, calib_size = determine_calibration(meta, project_root)

    raw_dir = run_dir / "raw"
    image_paths: List[Path] = []
    for ext in SUPPORTED_IMG_EXTS:
        image_paths.extend(raw_dir.glob(f"*{ext}"))
        image_paths.extend(raw_dir.glob(f"*{ext.upper()}"))
    image_paths = sorted(set(image_paths))
    if not image_paths:
        print(f"ERROR: No images found under {raw_dir} with supported extensions.")
        sys.exit(1)

    corridor_values = sorted({float(c) for c in args.corridors_mm})
    profile_step_mm = choose_profile_step_mm(args.profile_halfwidth_mm)

    summary_rows: List[Dict[str, Any]] = []
    condition_stats: Dict[float, Dict[str, Any]] = {
        c: {"samples": 0, "success": 0, "biases": [], "contrasts": [], "grad_peaks": [], "mtf50": [], "images": set()}
        for c in corridor_values
    }

    overlays_made = 0

    for img_path in image_paths:
        img0 = safe_imread(str(img_path))
        if img0 is None:
            print(f"WARN: Could not read image {img_path.name}, skipping.")
            continue
        if K is not None and dist is not None:
            img = safe_undistort(img0, K, dist, calib_size=calib_size, keep_fov=True)
        else:
            img = img0
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        detection = detect_tag_and_homography(
            gray,
            family=args.family,
            prefer_id=prefer_tag_id,
            px_per_mm_hint=px_per_mm_hint,
            tag_size_hint=args.tag_size_mm,
        )
        if detection is None:
            print(f"[{img_path.name}] No AprilTag detected, skipping frame.")
            continue
        tag_size_mm = detection["tag_size_mm"]
        H_tag2px = detection["H_tag2px"]
        if tag_size_mm is None or H_tag2px is None:
            print(f"[{img_path.name}] Could not determine tag size (need either --tag-size-mm or width_mm in frames.csv).")
            continue
        if px_per_mm_hint is None and detection["px_per_mm"] is not None:
            px_per_mm_hint = detection["px_per_mm"]

        gt_segment = get_gt_segment_mm(
            img_path.name,
            per_frame_gt=per_frame_gt,
            default_points= gt_points,
            default_line= gt_line,
            tag_size_mm=float(tag_size_mm),
            margin_mm=TAG_MARGIN_MM,
        )
        if gt_segment is None:
            print(f"[{img_path.name}] GT line unavailable after clipping; skipping.")
            continue

        tangent = gt_segment[1] - gt_segment[0]
        tangent_u = unit_vec(tangent)
        if np.linalg.norm(tangent_u) < 1e-8:
            print(f"[{img_path.name}] GT line degenerate; skipping.")
            continue
        normal_u = np.array([-tangent_u[1], tangent_u[0]], dtype=float)

        positions = generate_sample_positions(
            gt_segment,
            profile_halfwidth_mm=args.profile_halfwidth_mm,
            samples_per_line=args.samples_per_line if args.samples_per_line and args.samples_per_line > 0 else None,
            step_v_mm=args.step_v_mm if (not args.samples_per_line or args.samples_per_line <= 0) else None,
        )
        if not positions:
            print(f"[{img_path.name}] No sample positions generated; skipping.")
            continue

        records: List[Dict[str, Any]] = []
        per_corridor_stats = {
            c: {"total": 0, "success": 0, "biases": [], "contrasts": [], "grad_peaks": [], "mtf50": []}
            for c in corridor_values
        }
        normal_ticks_px: List[Tuple[np.ndarray, np.ndarray]] = []
        centers_px: List[np.ndarray] = []

        for point_mm, offset_mm in positions:
            point_mm = np.array(point_mm, dtype=float)
            base_tick_mm = np.vstack([
                point_mm - normal_u * 0.5,
                point_mm + normal_u * 0.5,
            ])
            tick_px = apply_H(H_tag2px, base_tick_mm)
            normal_ticks_px.append((tick_px[0], tick_px[1]))

            profile_data = sample_normal_profile(
                gray,
                H_tag2px,
                center_mm=point_mm,
                normal_mm=normal_u,
                profile_halfwidth_mm=args.profile_halfwidth_mm,
                step_mm=profile_step_mm,
                gauss_sigma_px=args.gauss_sigma_px,
            )
            if profile_data is None:
                for corridor in corridor_values:
                    per_corridor_stats[corridor]["total"] += 1
                    condition_stats[corridor]["samples"] += 1
                    record = {
                        "filename": img_path.name,
                        "corridor_mm": corridor,
                        "v_mm": offset_mm,
                        "center_mm": None,
                        "bias_mm": None,
                        "success": 0,
                        "weber_contrast": None,
                        "grad_peak": None,
                        "grad_snr": None,
                        "edge_sigma_px": None,
                        "mtf50_proxy": None,
                        "profile_step_mm": profile_step_mm,
                        "samples": 0,
                        "gauss_sigma_px": args.gauss_sigma_px,
                    }
                    records.append(record)
                continue

            dist_mm = profile_data["dist_mm"]
            profile = profile_data["profile"]
            s_px = profile_data["s_px"]
            samples_count = profile.shape[0]

            for corridor in corridor_values:
                per_corridor_stats[corridor]["total"] += 1
                detection_info = detect_seam_center_from_profile(
                    dist_mm,
                    profile,
                    s_px,
                    corridor_mm=float(corridor),
                )
                success = 0
                bias_mm = None
                center_coord_mm = None
                contrast = None
                grad_peak = None
                grad_snr = None
                edge_sigma_px = None
                mtf50 = None
                center_point_px = None
                if detection_info is not None:
                    bias_mm = float(detection_info["center_mm"])
                    center_point_mm = point_mm + normal_u * bias_mm
                    center_coord_mm = float(np.dot(center_point_mm, normal_u))
                    contrast = detection_info["contrast"]
                    grad_peak = detection_info["peak_grad"]
                    grad_snr = detection_info["grad_snr"]
                    edge_sigma_px = detection_info["edge_sigma_px"]
                    mtf50 = detection_info["mtf50_proxy"]
                    if contrast is not None and grad_peak is not None:
                        if (not math.isnan(float(contrast))) and (not math.isnan(float(grad_peak))):
                            if contrast >= args.min_contrast and grad_peak >= args.min_grad:
                                success = 1
                    if success:
                        per_corridor_stats[corridor]["success"] += 1
                        per_corridor_stats[corridor]["biases"].append(bias_mm)
                        if contrast is not None and not math.isnan(float(contrast)):
                            per_corridor_stats[corridor]["contrasts"].append(float(contrast))
                        if grad_peak is not None and not math.isnan(float(grad_peak)):
                            per_corridor_stats[corridor]["grad_peaks"].append(float(grad_peak))
                        if mtf50 is not None and not math.isnan(float(mtf50)):
                            per_corridor_stats[corridor]["mtf50"].append(float(mtf50))
                        center_pt = apply_H(H_tag2px, center_point_mm.reshape(1, 2))
                        center_point_px = center_pt[0]
                        centers_px.append(center_point_px)
                record = {
                    "filename": img_path.name,
                    "corridor_mm": corridor,
                    "v_mm": offset_mm,
                    "center_mm": center_coord_mm if center_coord_mm is not None else bias_mm,
                    "bias_mm": bias_mm,
                    "success": success,
                    "weber_contrast": contrast,
                    "grad_peak": grad_peak,
                    "grad_snr": grad_snr,
                    "edge_sigma_px": edge_sigma_px,
                    "mtf50_proxy": mtf50,
                    "profile_step_mm": profile_data["step_mm"],
                    "samples": samples_count,
                    "gauss_sigma_px": args.gauss_sigma_px,
                }
                records.append(record)
                condition_stats[corridor]["samples"] += 1
                if success:
                    condition_stats[corridor]["success"] += 1
                    condition_stats[corridor]["biases"].append(bias_mm)
                    if contrast is not None and not math.isnan(float(contrast)):
                        condition_stats[corridor]["contrasts"].append(float(contrast))
                    if grad_peak is not None and not math.isnan(float(grad_peak)):
                        condition_stats[corridor]["grad_peaks"].append(float(grad_peak))
                    if mtf50 is not None and not math.isnan(float(mtf50)):
                        condition_stats[corridor]["mtf50"].append(float(mtf50))

        profiles_path = local_obs_dir / f"profiles_{img_path.stem}.csv"
        write_profiles_csv(profiles_path, records)

        for corridor in corridor_values:
            stats = per_corridor_stats[corridor]
            biases = stats["biases"]
            total = stats["total"]
            success_count = stats["success"]
            condition_stats[corridor]["images"].add(img_path.name)
            success_rate = success_count / total if total else 0.0
            bias_median = float(np.median(biases)) if biases else float("nan")
            bias_mean = float(np.mean(biases)) if biases else float("nan")
            bias_std = float(np.std(biases, ddof=0)) if len(biases) > 1 else (0.0 if len(biases) == 1 else float("nan"))
            contrast_med = float(np.median(stats["contrasts"])) if stats["contrasts"] else float("nan")
            grad_peak_med = float(np.median(stats["grad_peaks"])) if stats["grad_peaks"] else float("nan")
            mtf50_med = float(np.median(stats["mtf50"])) if stats["mtf50"] else float("nan")
            summary_rows.append({
                "filename": img_path.name,
                "corridor_mm": corridor,
                "n_samples": total,
                "success_rate": success_rate,
                "bias_mm_median": bias_median,
                "bias_mm_mean": bias_mean,
                "bias_mm_std": bias_std,
                "weber_contrast_median": contrast_med,
                "grad_peak_median": grad_peak_med,
                "mtf50_proxy_median": mtf50_med,
            })
            if biases:
                print(
                    f"[{img_path.name}] corridor ±{corridor:.2f} mm :: "
                    f"{success_count}/{total} success ({success_rate*100:.1f}%), "
                    f"bias mean {bias_mean:+.3f} mm, std {bias_std:.3f} mm"
                )
            else:
                print(
                    f"[{img_path.name}] corridor ±{corridor:.2f} mm :: "
                    f"{success_count}/{total} success ({success_rate*100:.1f}%), no valid bias samples."
                )

        gt_px = apply_H(H_tag2px, np.vstack(gt_segment))
        corridor_lines_px: List[Tuple[np.ndarray, np.ndarray]] = []
        for corridor in corridor_values:
            offset = corridor
            plus = np.vstack([gt_segment[0] + normal_u * offset, gt_segment[1] + normal_u * offset])
            minus = np.vstack([gt_segment[0] - normal_u * offset, gt_segment[1] - normal_u * offset])
            plus_px = apply_H(H_tag2px, plus)
            minus_px = apply_H(H_tag2px, minus)
            corridor_lines_px.append((plus_px[0], plus_px[1]))
            corridor_lines_px.append((minus_px[0], minus_px[1]))
        overlay_path = overlays_dir / f"{img_path.stem}_localobs.png"
        save_overlay(
            img,
            overlay_path,
            detection["corners"],
            gt_px,
            corridor_lines_px,
            normal_ticks_px,
            centers_px,
            show=bool(args.show),
        )
        overlays_made += 1

    if args.show:
        print("Press any key in the overlay window to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    if summary_rows:
        write_summary_csv(local_obs_dir / "summary_per_image.csv", summary_rows)

    condition_rows: List[Dict[str, Any]] = []
    for corridor in corridor_values:
        stats = condition_stats[corridor]
        total_samples = stats["samples"]
        success_samples = stats["success"]
        biases = stats["biases"]
        success_rate = success_samples / total_samples if total_samples else 0.0
        bias_median = float(np.median(biases)) if biases else float("nan")
        bias_mean = float(np.mean(biases)) if biases else float("nan")
        bias_std = float(np.std(biases, ddof=0)) if len(biases) > 1 else (0.0 if len(biases) == 1 else float("nan"))
        contrast_med = float(np.median(stats["contrasts"])) if stats["contrasts"] else float("nan")
        grad_peak_med = float(np.median(stats["grad_peaks"])) if stats["grad_peaks"] else float("nan")
        mtf50_med = float(np.median(stats["mtf50"])) if stats["mtf50"] else float("nan")
        condition_row = {
            "corridor_mm": corridor,
            "n_images": len(stats["images"]),
            "n_samples_total": total_samples,
            "success_rate": success_rate,
            "bias_mm_median": bias_median,
            "bias_mm_mean": bias_mean,
            "bias_mm_std": bias_std,
            "weber_contrast_median": contrast_med,
            "grad_peak_median": grad_peak_med,
            "mtf50_proxy_median": mtf50_med,
        }
        condition_rows.append(condition_row)
    if condition_rows:
        write_condition_summary_csv(local_obs_dir / "summary_per_condition.csv", condition_rows)

    for corridor in corridor_values:
        make_histogram(condition_stats[corridor]["biases"], corridor, plots_dir)
    make_precision_plot(condition_rows, plots_dir)
    make_success_plot(condition_rows, plots_dir)
    make_bias_boxplot_if_possible(condition_stats, meta, plots_dir)

    print(f"Local observability outputs saved to {local_obs_dir}")
    if overlays_made:
        print(f"Generated {overlays_made} overlay image(s).")
    else:
        print("No overlays generated (no valid detections).")


# ---------------------- CLI stub (same vibe) -----------------
if __name__ == "__main__":
    # ==== USER-EDITABLE DEFAULTS ====
    RUN_ID = "23_al_rough_flat_butt_2mm"
    CALIB  = "data/calibration/calibration_data.npz"
    OUTDIR = f"runs/{RUN_ID}/local_obs"
    TAG_SIZE_MM = 40
    TAG_FAMILY  = "tag36h11"

    # corridor half-widths (mm)
    CORRIDORS_MM = ["0.5", "1.0", "2.0", "4.0"]

    # ---- Ground-truth override (set one of these) ----
    GT_OVERRIDE = {
        "mode": "points",   # "points" or "line" or None
        "points": {         # used when mode == "points"
            "x1": -28.88, "y1": 0.0,
            "x2": -28.88, "y2": 40.0,
        },
        "line": {           # used when mode == "line"
            "a": 40.0, "b": 0.0, "c": 1155.08,  # example for x = -14.77 => c = -(a*x1+b*y1)
        },
    }
    import sys
    sys.argv = [
        "local_observability.py",
        "--run-id", RUN_ID,
        "--corridors-mm", *CORRIDORS_MM,
        "--samples-per-line", "10",
        "--profile-halfwidth-mm", "3.0",
        "--gauss-sigma-px", "1.0",
        "--min-contrast", "0.05",
        "--min-grad", "10.0",
        "--tag-size-mm", str(TAG_SIZE_MM),
        "--family", TAG_FAMILY,
        "--show", "0",
    ]

    # Optional sanity check for pupil_apriltags like in your other scripts
    try:
        import pupil_apriltags  # noqa: F401
    except Exception:
        py = sys.executable.replace("\\", "/")
        print(
            "\nMissing dependency: pupil-apriltags\n"
            f"Install it once with:\n  \"{py}\" -m pip install --upgrade pip setuptools wheel\n"
            f"  \"{py}\" -m pip install pupil-apriltags\n"
        )
        sys.exit(1)

    # ==== RUN ====
    main()
