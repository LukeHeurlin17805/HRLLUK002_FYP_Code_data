#!/usr/bin/env python3
"""
Ground-Truth vs Detection (Axis-aligned seam evaluation) + Basic Plots
======================================================================
Supports weld seams that are predominantly horizontal or vertical. The script:
  - auto-detects whether the GT points describe a horizontal or vertical seam
  - compares detected lines using angle + the relevant axis offset (y for horizontal, x for vertical)
  - optionally compares width_mm vs gt_gap_mm
  - clusters detections in (angle_deg, axis offset) space for a consensus seam
  - writes:
      - runs/<run_id>/analysis_with_gt.csv
      - runs/<run_id>/meta_eval_<YYYYmmdd_HHMMSS>.yaml   (unique file per run)
      - runs/<run_id>/meta_eval_latest.yaml              (updated each run)
      - appends a summary row to runs/all_runs_summary.csv
  - plots:
      - runs/<run_id>/plots/hist_vertical_offset.png (horizontal runs)
      - runs/<run_id>/plots/hist_horizontal_offset.png (vertical runs)
      - runs/<run_id>/plots/hist_primary_offset.png
      - runs/<run_id>/plots/hist_angle_error.png
      - runs/<run_id>/plots/offset_vs_frame.png
      - runs/<run_id>/plots/angle_error_vs_frame.png
      - runs/<run_id>/plots/angle_vs_offset_scatter.png
      - runs/<run_id>/plots/gap_vs_frame.png (if width + GT gap available)
      - runs/<run_id>/plots/gap_histogram.png (if width + GT gap available)
      - runs/<run_id>/plots/gap_error_histogram.png (if width + GT gap available)
"""
import csv, math, sys, json, statistics
from pathlib import Path
from datetime import datetime, timezone
# Optional: PyYAML for nicer YAML. Falls back to minimal writer if missing.
try:
    import yaml  # type: ignore
except Exception:
    yaml = None
# Plot deps (optional but recommended)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# ========= Tunables (edit as needed) =========
# Outlier checks (vs GT)
OUTLIER_TOL = {
    "angle_deg": 5.0,        # deg, |angle_err_deg|
    "line_mm":  3.0,         # mm,  |cy - gt_y|
    "gap_abs_mm": 1.0,       # mm,  |width_mm - gt_gap_mm|
    "gap_ratio": 2.0,        # unitless, width_mm / gt_gap_mm
}
# Consensus clustering tolerances (on angle + cy-offset)
CONS_TOL = {
    "angle_deg": 2.0,        # deg: max angular diff to be in same cluster
    "line_mm":  1.5,         # mm: max diff in (cy - gt_y) to be in same cluster
    "min_cluster_size": 3,   # discard clusters smaller than this
}
# Meta naming (we DO NOT touch any existing meta.yaml)
META_BASENAME_PREFIX = "meta_eval"   # will write meta_eval_<timestamp>.yaml + meta_eval_latest.yaml
# Auto-generate plots at the end?
GENERATE_PLOTS = True
ORIENTATION_META = {
    "horizontal": {
        "primary_axis": "y",
        "offset_label": "Vertical offset (cy - gt_y) [mm]",
        "offset_title": "Distribution of Vertical Offset",
        "hist_filename": "hist_vertical_offset.png",
        "reference_label": "gt_y",
    },
    "vertical": {
        "primary_axis": "x",
        "offset_label": "Horizontal offset (cx - gt_x) [mm]",
        "offset_title": "Distribution of Horizontal Offset",
        "hist_filename": "hist_horizontal_offset.png",
        "reference_label": "gt_x",
    },
}
DEFAULT_ORIENTATION = "horizontal"
# ============================================
# Extra fields the output CSV will include
HDR_OUT_EXTRA = [
    # GT line data (written every row for traceability)
    "gt_x1_mm","gt_y1_mm","gt_x2_mm","gt_y2_mm",
    "gt_theta_deg","gt_theta_raw_deg",
    "gt_orientation","gt_primary_axis","gt_reference_mm",
    "gt_gap_mm",
    # Estimated line coefficients (unit normal)
    "est_line_a","est_line_b","est_line_c",
    # Line-to-line metrics (primary geometry)
    "angle_err_deg",
    "line_offset_signed_mm","line_offset_abs_mm",
    # Legacy point-vs-line (kept for continuity/plots if you need it)
    "lat_err_signed_mm","lat_err_abs_mm",
    # Consensus info
    "consensus_member","consensus_id","consensus_size",
    "consensus_angle_deg","consensus_cx_mm","consensus_cy_mm","consensus_primary_mm",
    "angle_err_vs_cons_deg","lat_err_vs_cons_mm",
]
# ---------- Helpers ----------
def _now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
def _ts_compact():
    return datetime.now().strftime("%Y%m%d_%H%M%S")
def ask_float(prompt, default=None):
    while True:
        sfx = f" [{default}]" if default is not None else ""
        val = input(f"{prompt}{sfx}: ").strip()
        if val == "" and default is not None:
            try:
                return float(default)
            except ValueError:
                pass
        try:
            return float(val)
        except ValueError:
            print("  ✖ Please enter a number.")
def _safe_float(row, key):
    try:
        return float(row[key])
    except Exception:
        return None
# Force-horizontal GT seam at y = mean(y1,y2)
# Represented as ax+by+c=0 with a=0, b=1, c=-gt_y and theta_gt=0° (direction along +x)
# Determine GT seam orientation (horizontal vs vertical)
def build_axis_aligned_gt(x1, y1, x2, y2):
    dx = x2 - x1
    dy = y2 - y1
    orientation = "vertical" if abs(dy) > abs(dx) else "horizontal"
    meta = ORIENTATION_META[orientation]
    if orientation == "horizontal":
        gt_coord = (y1 + y2) / 2.0
        a_gt, b_gt, c_gt = 0.0, 1.0, -gt_coord
        theta_gt = 0.0
    else:
        gt_coord = (x1 + x2) / 2.0
        a_gt, b_gt, c_gt = 1.0, 0.0, -gt_coord
        theta_gt = 90.0
    theta_raw = math.degrees(math.atan2(dy, dx)) % 180.0 if (abs(dx) > 1e-9 or abs(dy) > 1e-9) else theta_gt
    return {
        "orientation": orientation,
        "primary_axis": meta["primary_axis"],
        "gt_coord": gt_coord,
        "line": (a_gt, b_gt, c_gt),
        "theta_deg": theta_gt,
        "theta_raw_deg": theta_raw,
    }
# Smallest angular difference mod 180, folded to [0,90]
# Smallest angular difference mod 180, folded to [0,90]
def angle_error_deg(est_deg, gt_deg):
    d = abs((est_deg - gt_deg) % 180.0)
    return min(d, 180.0 - d)
# ---------- Consensus helpers ----------
def _cluster_greedy(dets, ang_tol, line_tol, min_size):
    """
    Greedy clustering in (angle_deg, axis offset).
    dets: list of dicts: {"idx", "angle_deg", "line_off", "cx", "cy", "primary_val"}
    Returns list of clusters sorted by size desc.
    """
    clusters = []
    for d in dets:
        placed = False
        for cl in clusters:
            ang_med = statistics.median(cl["angles"])
            off_med = statistics.median(cl["offs"])
            if angle_error_deg(d["angle_deg"], ang_med) <= ang_tol and abs(d["line_off"] - off_med) <= line_tol:
                cl["idxs"].append(d["idx"])
                cl["angles"].append(d["angle_deg"])
                cl["offs"].append(d["line_off"])
                cl["cxs"].append(d["cx"])
                cl["cys"].append(d["cy"])
                cl.setdefault("primary_vals", []).append(d.get("primary_val", d["line_off"]))
                placed = True
                break
        if not placed:
            clusters.append({
                "id": len(clusters),
                "idxs": [d["idx"]],
                "angles": [d["angle_deg"]],
                "offs": [d["line_off"]],
                "cxs": [d["cx"]],
                "cys": [d["cy"]],
                "primary_vals": [d.get("primary_val", d["line_off"])],
            })
    clusters = [c for c in clusters if len(c["idxs"]) >= min_size]
    clusters.sort(key=lambda c: len(c["idxs"]), reverse=True)
    return clusters
# ---------- Plot helpers (integrated from your second script)
# ---------- Plot helpers (integrated from your second script)
# ---------- Plot helpers (integrated from your second script)
# ---------- Plot helpers (integrated from your second script) ----------
def get_gt_y_from_csv_df(df: pd.DataFrame) -> float | None:
    """Return reference GT y (mm) from CSV.
    Priority: mean(gt_y1_mm, gt_y2_mm) -> from est_line (a=0,b=1,c=-gt_y) -> None.
    """
    y1 = pd.to_numeric(df.get("gt_y1_mm"), errors="coerce")
    y2 = pd.to_numeric(df.get("gt_y2_mm"), errors="coerce")
    if y1 is not None and y2 is not None and not y1.dropna().empty and not y2.dropna().empty:
        return float(np.nanmean([y1.iloc[0], y2.iloc[0]]))
    a = pd.to_numeric(df.get("est_line_a"), errors="coerce")
    b = pd.to_numeric(df.get("est_line_b"), errors="coerce")
    c = pd.to_numeric(df.get("est_line_c"), errors="coerce")
    if a is not None and b is not None and c is not None:
        m = (~a.isna()) & (~b.isna()) & (~c.isna())
        if m.any():
            aa, bb, cc = a[m].median(), b[m].median(), c[m].median()
            if np.isfinite(aa) and np.isfinite(bb) and np.isfinite(cc) and abs(aa) < 1e-3 and abs(bb - 1.0) < 1e-3:
                return float(-cc)
    return None
def get_gt_x_from_csv_df(df: pd.DataFrame) -> float | None:
    """Return reference GT x (mm) from CSV.
    Priority: mean(gt_x1_mm, gt_x2_mm) -> from est_line (a=1,b=0,c=-gt_x) -> None.
    """
    x1 = pd.to_numeric(df.get("gt_x1_mm"), errors="coerce")
    x2 = pd.to_numeric(df.get("gt_x2_mm"), errors="coerce")
    if x1 is not None and x2 is not None and not x1.dropna().empty and not x2.dropna().empty:
        return float(np.nanmean([x1.iloc[0], x2.iloc[0]]))
    a = pd.to_numeric(df.get("est_line_a"), errors="coerce")
    b = pd.to_numeric(df.get("est_line_b"), errors="coerce")
    c = pd.to_numeric(df.get("est_line_c"), errors="coerce")
    if a is not None and b is not None and c is not None:
        m = (~a.isna()) & (~b.isna()) & (~c.isna())
        if m.any():
            aa, bb, cc = a[m].median(), b[m].median(), c[m].median()
            if np.isfinite(aa) and np.isfinite(bb) and np.isfinite(cc) and abs(aa - 1.0) < 1e-3 and abs(bb) < 1e-3:
                return float(-cc)
    return None
def infer_orientation_from_df(df: pd.DataFrame) -> str:
    col = df.get("gt_orientation")
    if col is not None:
        vals = col.dropna()
        if not vals.empty:
            cand = str(vals.iloc[0]).strip().lower()
            if cand in ORIENTATION_META:
                return cand
    axis_col = df.get("gt_primary_axis")
    if axis_col is not None:
        vals = axis_col.dropna()
        if not vals.empty:
            axis = str(vals.iloc[0]).strip().lower()
            for orient, meta in ORIENTATION_META.items():
                if meta["primary_axis"] == axis:
                    return orient
    theta = pd.to_numeric(df.get("gt_theta_deg"), errors="coerce")
    if theta is not None and not theta.dropna().empty:
        t = float(theta.iloc[0]) % 180.0
        if abs(t - 90.0) < 15.0:
            return "vertical"
    return DEFAULT_ORIENTATION
def get_reference_coord_from_df(df: pd.DataFrame, orientation: str) -> float | None:
    ref = pd.to_numeric(df.get("gt_reference_mm"), errors="coerce")
    if ref is not None and not ref.dropna().empty:
        return float(ref.iloc[0])
    if orientation == "vertical":
        return get_gt_x_from_csv_df(df)
    return get_gt_y_from_csv_df(df)
def get_primary_offset_series(df: pd.DataFrame, orientation: str) -> pd.Series:
    lat = pd.to_numeric(df.get("lat_err_signed_mm"), errors="coerce")
    if lat is not None and not lat.dropna().empty:
        return lat
    ref = get_reference_coord_from_df(df, orientation)
    if ref is None:
        return pd.Series(index=df.index, dtype=float)
    axis_col = "cx_mm" if orientation == "vertical" else "cy_mm"
    vals = pd.to_numeric(df.get(axis_col), errors="coerce")
    if vals is None:
        return pd.Series(index=df.index, dtype=float)
    return vals - ref
def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df
def ensure_outdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)
def plot_basic_histograms_from_csv(csv_path: Path, out_dir: Path) -> None:
    df = pd.read_csv(csv_path)
    df = coerce_numeric(df, [
        "angle_err_deg", "lat_err_signed_mm",
        "cx_mm", "cy_mm",
        "gt_x1_mm", "gt_x2_mm", "gt_y1_mm", "gt_y2_mm", "gt_reference_mm",
        "est_line_a", "est_line_b", "est_line_c"
    ])
    ensure_outdir(out_dir)
    orientation = infer_orientation_from_df(df)
    meta = ORIENTATION_META.get(orientation, ORIENTATION_META[DEFAULT_ORIENTATION])
    lat = get_primary_offset_series(df, orientation).dropna()
    if len(lat) > 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(lat, bins=20, alpha=0.8)
        ax.axvline(0, linestyle="--", linewidth=1)
        ax.set_xlabel(meta["offset_label"])
        ax.set_ylabel("Count")
        ax.set_title(meta["offset_title"])
        fig.tight_layout()
        fig.savefig(out_dir / meta["hist_filename"], dpi=160)
        fig.savefig(out_dir / "hist_primary_offset.png", dpi=160)
        plt.close(fig)
    ang = pd.to_numeric(df.get("angle_err_deg"), errors="coerce").dropna()
    if len(ang) > 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(ang, bins=20, alpha=0.8)
        ax.axvline(0, linestyle="--", linewidth=1)
        ax.set_xlabel("Angle error (deg)")
        ax.set_ylabel("Count")
        ax.set_title("Distribution of Angle Error")
        fig.tight_layout()
        fig.savefig(out_dir / "hist_angle_error.png", dpi=160)
        plt.close(fig)
# ---------- Main ----------
# ---------- Main ----------
def main():
    print("\n=== GT vs Detected Seam (Axis-aligned Evaluation) with Consensus ===\n")
    run_id = input("Enter run_ID (e.g. 1_al_pol_abv_butt_5mm): ").strip()
    if not run_id:
        print("- Must supply a run_ID")
        return
    run_dir = Path("runs") / run_id
    in_csv = run_dir / "frames.csv"
    if not in_csv.exists():
        print(f"- No frames.csv found at {in_csv}")
        return
    out_csv = run_dir / "analysis_with_gt.csv"
    print("\nEnter two ground-truth points (mm) measured in the AprilTag frame:")
    print("  x = distance from LEFT outer black edge; y = distance from TOP outer black edge (downwards +).")
    x1 = ask_float("GT P1: x1_mm")
    y1 = ask_float("GT P1: y1_mm")
    x2 = ask_float("GT P2: x2_mm")
    y2 = ask_float("GT P2: y2_mm")
    gt_gap_mm = ask_float("GT seam gap width (mm)", default=None)
    gt_info = build_axis_aligned_gt(x1, y1, x2, y2)
    orientation = gt_info["orientation"]
    primary_axis = gt_info["primary_axis"]
    gt_coord = gt_info["gt_coord"]
    a_gt, b_gt, c_gt = gt_info["line"]
    theta_gt = gt_info["theta_deg"]
    theta_raw = gt_info["theta_raw_deg"]
    axis_label = "y" if primary_axis == "y" else "x"
    print(f"\nAssuming GT seam is {orientation.upper()} (comparing {axis_label.upper()} values).")
    if abs(theta_raw - theta_gt) > 0.25:
        print(f"  Raw GT angle from inputs: {theta_raw:.3f}?")
    print(f"  Reference GT {axis_label} = {gt_coord:.6f} mm | theta_gt = {theta_gt:.3f}?")
    if gt_gap_mm is not None:
        print(f"  Using GT gap width: {gt_gap_mm:.3f} mm")
    rows = []
    with in_csv.open(newline="", encoding="utf-8") as f_in:
        reader = csv.DictReader(f_in)
        if not reader.fieldnames:
            print("\n- Could not read header from frames.csv")
            sys.exit(1)
        required = {"cx_mm", "cy_mm", "angle_deg_w"}
        missing = [k for k in required if k not in reader.fieldnames]
        if missing:
            print(f"\n- CSV is missing required columns: {missing}")
            print("  Need at least: cx_mm, cy_mm, angle_deg_w (mm-frame).")
            sys.exit(1)
        has_filename = "filename" in reader.fieldnames
        has_est_width = "width_mm" in reader.fieldnames
        for idx, raw in enumerate(reader):
            rec = {
                "raw": raw,
                "idx": idx,
                "filename": raw.get("filename", f"row_{idx+1}") if has_filename else f"row_{idx+1}",
                "valid": False,
                "width_mm": _safe_float(raw, "width_mm") if has_est_width else None,
            }
            try:
                cx = float(raw["cx_mm"])
                cy = float(raw["cy_mm"])
                th = float(raw["angle_deg_w"]) % 180.0
                primary_val = cy if primary_axis == "y" else cx
                line_off = primary_val - gt_coord
                ang_err = angle_error_deg(th, theta_gt)
                est_line = (0.0, 1.0, -cy) if primary_axis == "y" else (1.0, 0.0, -cx)
                rec.update({
                    "valid": True,
                    "cx": cx,
                    "cy": cy,
                    "th": th,
                    "primary_val": primary_val,
                    "ang_err": ang_err,
                    "line_off": line_off,
                    "line_off_abs": abs(line_off),
                    "lat_signed": line_off,
                    "lat_abs": abs(line_off),
                    "est_line": est_line,
                })
            except Exception:
                pass
            rows.append(rec)
    n_rows = len(rows)
    n_eval = sum(1 for r in rows if r["valid"])
    dets = [
        {
            "idx": r["idx"],
            "angle_deg": r["th"],
            "line_off": r["line_off"],
            "cx": r.get("cx"),
            "cy": r.get("cy"),
            "primary_val": r.get("primary_val"),
        }
        for r in rows if r["valid"]
    ]
    clusters = _cluster_greedy(dets, CONS_TOL["angle_deg"], CONS_TOL["line_mm"], CONS_TOL["min_cluster_size"])
    consensus = None
    if clusters:
        best = clusters[0]
        cons_angle = statistics.median(best["angles"])
        cons_cx = statistics.median(best["cxs"])
        cons_cy = statistics.median(best["cys"])
        primary_vals = best.get("primary_vals", [])
        cons_primary = statistics.median(primary_vals) if primary_vals else (cons_cy if primary_axis == "y" else cons_cx)
        consensus = {
            "id": best["id"],
            "size": len(best["idxs"]),
            "angle_deg": cons_angle,
            "cx": cons_cx,
            "cy": cons_cy,
            "primary_axis": primary_axis,
            "primary_coord": cons_primary,
            "member_idxs": set(best["idxs"]),
        }
    base_header = list(rows[0]["raw"].keys()) if rows else []
    out_header = base_header + [h for h in HDR_OUT_EXTRA if h not in base_header]
    angle_errs = []
    line_abs = []
    lat_abs = []
    gap_vals = []
    gap_abs_errs = []
    gap_ratios = []
    outlier_count = 0
    outlier_reasons = {"angle": 0, "line": 0, "gap_abs": 0, "gap_ratio": 0}
    outlier_examples = []
    with out_csv.open("w", newline="", encoding="utf-8") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=out_header)
        writer.writeheader()
        for r in rows:
            row = dict(r["raw"])
            row.update({
                "gt_x1_mm": f"{x1:.6f}", "gt_y1_mm": f"{y1:.6f}",
                "gt_x2_mm": f"{x2:.6f}", "gt_y2_mm": f"{y2:.6f}",
                "gt_theta_deg": f"{theta_gt:.6f}",
                "gt_theta_raw_deg": f"{theta_raw:.6f}",
                "gt_orientation": orientation,
                "gt_primary_axis": primary_axis,
                "gt_reference_mm": f"{gt_coord:.6f}",
                "gt_gap_mm": f"{gt_gap_mm:.6f}" if gt_gap_mm is not None else "",
                "est_line_a": "", "est_line_b": "", "est_line_c": "",
                "angle_err_deg": "",
                "line_offset_signed_mm": "", "line_offset_abs_mm": "",
                "lat_err_signed_mm": "", "lat_err_abs_mm": "",
                "consensus_member": 0,
                "consensus_id": "" if consensus is None else str(consensus["id"]),
                "consensus_size": "" if consensus is None else str(consensus["size"]),
                "consensus_angle_deg": "" if consensus is None else f"{consensus['angle_deg']:.6f}",
                "consensus_cx_mm": "" if consensus is None else f"{consensus['cx']:.6f}",
                "consensus_cy_mm": "" if consensus is None else f"{consensus['cy']:.6f}",
                "consensus_primary_mm": "" if consensus is None else f"{consensus['primary_coord']:.6f}",
                "angle_err_vs_cons_deg": "",
                "lat_err_vs_cons_mm": "",
            })
            if not r["valid"]:
                writer.writerow(row)
                continue
            est_a, est_b, est_c = r["est_line"]
            row["est_line_a"] = f"{est_a:.6f}"
            row["est_line_b"] = f"{est_b:.6f}"
            row["est_line_c"] = f"{est_c:.6f}"
            row["angle_err_deg"] = f"{r['ang_err']:.6f}"
            row["line_offset_signed_mm"] = f"{r['line_off']:.6f}"
            row["line_offset_abs_mm"] = f"{r['line_off_abs']:.6f}"
            row["lat_err_signed_mm"] = f"{r['lat_signed']:.6f}"
            row["lat_err_abs_mm"] = f"{r['lat_abs']:.6f}"
            angle_errs.append(r["ang_err"])
            line_abs.append(r["line_off_abs"])
            lat_abs.append(r["lat_abs"])
            gap_abs_err = None
            gap_ratio = None
            if (gt_gap_mm is not None) and (gt_gap_mm > 0) and (r["width_mm"] is not None):
                gap_vals.append(r["width_mm"])
                gap_abs_err = abs(r["width_mm"] - gt_gap_mm)
                gap_abs_errs.append(gap_abs_err)
                gap_ratio = r["width_mm"] / gt_gap_mm
                gap_ratios.append(gap_ratio)
            reasons = []
            if r["ang_err"] > OUTLIER_TOL["angle_deg"]:
                outlier_reasons["angle"] += 1
                reasons.append(f"angle>{OUTLIER_TOL['angle_deg']} ({r['ang_err']:.2f})")
            if r["line_off_abs"] > OUTLIER_TOL["line_mm"]:
                outlier_reasons["line"] += 1
                reasons.append(f"|offset|>{OUTLIER_TOL['line_mm']}mm ({r['line_off_abs']:.2f})")
            if gap_abs_err is not None and gap_abs_err > OUTLIER_TOL["gap_abs_mm"]:
                outlier_reasons["gap_abs"] += 1
                reasons.append(f"|gap-gt|>{OUTLIER_TOL['gap_abs_mm']}mm ({gap_abs_err:.2f})")
            if gap_ratio is not None and gap_ratio > OUTLIER_TOL["gap_ratio"]:
                outlier_reasons["gap_ratio"] += 1
                reasons.append(f"gap_ratio>{OUTLIER_TOL['gap_ratio']} ({gap_ratio:.2f})")
            if reasons:
                outlier_count += 1
                if len(outlier_examples) < 10:
                    outlier_examples.append({
                        "frame": r["filename"],
                        "reasons": reasons
                    })
            if consensus is not None:
                row["consensus_member"] = 1 if r["idx"] in consensus["member_idxs"] else 0
                row["angle_err_vs_cons_deg"] = f"{angle_error_deg(r['th'], consensus['angle_deg']):.6f}"
                row["lat_err_vs_cons_mm"] = f"{(r['primary_val'] - consensus['primary_coord']):.6f}"
            writer.writerow(row)
    if n_eval > 0:
        ang_mean = sum(angle_errs)/n_eval if angle_errs else float("nan")
        ang_max  = max(angle_errs) if angle_errs else float("nan")
        line_mean = sum(line_abs)/n_eval if line_abs else float("nan")
        line_max  = max(line_abs) if line_abs else float("nan")
        lat_mean  = sum(lat_abs)/n_eval if lat_abs else float("nan")
        lat_max   = max(lat_abs) if lat_abs else float("nan")
    else:
        ang_mean = ang_max = line_mean = line_max = lat_mean = lat_max = float("nan")
    gap_summary = {}
    if gap_vals:
        gap_summary = {
            "width_mm_mean": sum(gap_vals)/len(gap_vals),
            "gap_abs_err_mean_mm": (sum(gap_abs_errs)/len(gap_abs_errs)) if gap_abs_errs else None,
            "gap_abs_err_max_mm": (max(gap_abs_errs)) if gap_abs_errs else None,
            "gap_ratio_mean": (sum(gap_ratios)/len(gap_ratios)) if gap_ratios else None,
            "gap_ratio_max": (max(gap_ratios)) if gap_ratios else None,
            "gt_gap_mm_used": gt_gap_mm,
        }
    cons_members = [r for r in rows if r.get("valid") and consensus and r["idx"] in consensus["member_idxs"]]
    cons_n = len(cons_members) if consensus else 0
    if cons_n:
        cons_line_abs = [abs(r["primary_val"] - consensus["primary_coord"]) for r in cons_members]
        cons_ang_errs = [angle_error_deg(r["th"], consensus["angle_deg"]) for r in cons_members]
        cons_line_mean = sum(cons_line_abs)/cons_n
        cons_ang_mean = sum(cons_ang_errs)/cons_n
    else:
        cons_line_mean = None
        cons_ang_mean = None
    summary_file = Path("runs") / "all_runs_summary.csv"
    summary_row = {
        "run_ID": run_id,
        "gt_x1_mm": x1, "gt_y1_mm": y1, "gt_x2_mm": x2, "gt_y2_mm": y2,
        "gt_theta_deg": theta_gt,
        "frames_evaluated": n_eval,
        "angle_err_mean_deg": ang_mean,
        "angle_err_max_deg": ang_max,
        "line_offset_mean_mm": line_mean,
        "line_offset_max_mm": line_max,
        "consensus_size": (consensus["size"] if consensus else 0),
        "consensus_angle_mean_err_deg": cons_ang_mean,
        "consensus_line_offset_mean_mm": cons_line_mean,
    }
    write_header = not summary_file.exists()
    with summary_file.open("a", newline="", encoding="utf-8") as f_sum:
        writer = csv.DictWriter(f_sum, fieldnames=list(summary_row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(summary_row)
    ts = _ts_compact()
    meta_yaml_latest = run_dir / f"{META_BASENAME_PREFIX}_latest.yaml"
    meta = {
        "generated_at": _now_iso(),
        "run_id": run_id,
        "inputs": {
            "frames_csv": str(in_csv),
            "gt_points_mm": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "gt_gap_mm": gt_gap_mm,
        },
        "thresholds": {
            "outlier": OUTLIER_TOL,
            "consensus": CONS_TOL,
        },
        "gt_line": {
            "a": a_gt,
            "b": b_gt,
            "c": c_gt,
            "theta_deg": theta_gt,
            "theta_raw_deg": theta_raw,
            "orientation": orientation,
            "primary_axis": primary_axis,
            "reference_mm": gt_coord,
        },
        "results": {
            "frames_total": n_rows,
            "frames_evaluated": n_eval,
            "angle_error_deg": {"mean": ang_mean, "max": ang_max},
            "line_offset_mm": {"mean": line_mean, "max": line_max},
            "lateral_point_mm": {"mean": lat_mean, "max": lat_max},
            **({"gap_stats": gap_summary} if gap_summary else {}),
            "outliers": {
                "count": outlier_count,
                "fraction": (outlier_count / n_eval) if n_eval else None,
                "reasons_breakdown": outlier_reasons,
                "examples": outlier_examples,
            },
            "consensus": (
                {
                    "exists": True,
                    "id": consensus["id"],
                    "size": consensus["size"],
                    "angle_deg": consensus["angle_deg"],
                    "centroid_mm": {"cx": consensus["cx"], "cy": consensus["cy"]},
                    "primary_axis": consensus["primary_axis"],
                    "primary_coord_mm": consensus["primary_coord"],
                    "line": (
                        {"a": 0.0, "b": 1.0, "c": -consensus["cy"]}
                        if primary_axis == "y"
                        else {"a": 1.0, "b": 0.0, "c": -consensus["cx"]}
                    ),
                    "clusters_found": [
                        {
                            "id": c["id"],
                            "size": len(c["idxs"]),
                            "angle_med_deg": statistics.median(c["angles"]),
                            "line_off_med_mm": statistics.median(c["offs"]),
                        }
                        for c in clusters
                    ],
                }
                if consensus else
                {
                    "exists": False,
                    "clusters_found": [
                        {
                            "id": c["id"],
                            "size": len(c["idxs"]),
                            "angle_med_deg": statistics.median(c["angles"]),
                            "line_off_med_mm": statistics.median(c["offs"]),
                        }
                        for c in clusters
                    ],
                }
            ),
            "files": {
                "per_frame_csv": str(out_csv),
                "global_summary_csv": str(summary_file),
                "meta_yaml_latest": str(meta_yaml_latest),
            }
        }
    }
    def _dump_minimal_yaml(obj, indent=0):
        sp = "  " * indent
        if isinstance(obj, dict):
            lines = []
            for k, v in obj.items():
                if isinstance(v, (dict, list)):
                    lines.append(f"{sp}{k}:")
                    lines.append(_dump_minimal_yaml(v, indent+1))
                else:
                    lines.append(f"{sp}{k}: {json.dumps(v, ensure_ascii=False)}")
            return "\n".join(lines)
        elif isinstance(obj, list):
            lines = []
            for it in obj:
                if isinstance(it, (dict, list)):
                    lines.append(f"{sp}-")
                    lines.append(_dump_minimal_yaml(it, indent+1))
                else:
                    lines.append(f"{sp}- {json.dumps(it, ensure_ascii=False)}")
            return "\n".join(lines)
        else:
            return f"{sp}{json.dumps(obj, ensure_ascii=False)}"
    if yaml is not None:
        with meta_yaml_latest.open("w", encoding="utf-8") as f:
            yaml.safe_dump(meta, f, sort_keys=False, allow_unicode=True)
    else:
        with meta_yaml_latest.open("w", encoding="utf-8") as f:
            f.write(_dump_minimal_yaml(meta) + "\n")
    if GENERATE_PLOTS:
        plots_dir = run_dir / "plots"
        plot_basic_histograms_from_csv(out_csv, plots_dir)
    print(f"\nProcessed {n_rows} rows | evaluated {n_eval} detections.")
    if consensus:
        print(f"Consensus seam: angle={consensus['angle_deg']:.2f}?, size={consensus['size']} frames.")
    else:
        print("No consensus seam cluster found (not enough consistent detections).")
    print(f"-> Detailed per-frame CSV: {out_csv}")
    print(f"-> Updated global summary: {summary_file}")
    print(f"-> Meta (latest): {meta_yaml_latest}")
    if GENERATE_PLOTS:
        print(f"-> Plots saved in: {run_dir/'plots'}")
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nAborted by user.")
