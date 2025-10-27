#!/usr/bin/env python3
# Robust camera calibration with chessboard (multi-size, SB detector, fallbacks)
# Notes:
# - pattern sizes are INNER CORNERS (columns x rows), not squares.
# - (cols, rows) = (horizontal count, vertical count) in the image.

from __future__ import annotations
from pathlib import Path
import argparse, json
import numpy as np
import cv2 as cv
from typing import List, Tuple, Optional

# -----------------------
# Pruning configuration
# -----------------------
MAX_PRUNE_ROUNDS = 3          # do up to 3 prune-recalibrate rounds
PRUNE_FACTOR = 2.0            # keep if err <= max(median*PRUNE_FACTOR, ABS_CUTOFF)
ABS_CUTOFF = 0.7              # px

def find_images(img_dir: Path) -> List[Path]:
    exts = {".jpg",".jpeg",".png",".bmp",".tif",".tiff",".JPG",".JPEG",".PNG",".BMP",".TIF",".TIFF"}
    return sorted([p for p in img_dir.iterdir() if p.suffix in exts])

def parse_try_sizes(s: str) -> List[Tuple[int,int]]:
    # e.g. "6x5,7x9,9x7"
    sizes = []
    for token in s.split(","):
        token = token.strip().lower().replace("×","x")
        if "x" not in token: 
            continue
        a,b = token.split("x")
        try:
            sizes.append((int(a), int(b)))
        except:
            pass
    # dedupe preserving order
    out, seen = [], set()
    for sz in sizes:
        if sz not in seen:
            out.append(sz); seen.add(sz)
    return out

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def reprojection_errors(objpoints, imgpoints, rvecs, tvecs, K, dist):
    per_view_rmse = []
    total_err_sq = 0.0
    total_pts = 0
    for objp_i, imgp_i, rvec, tvec in zip(objpoints, imgpoints, rvecs, tvecs):
        proj, _ = cv.projectPoints(objp_i, rvec, tvec, K, dist)
        err_sq_i = cv.norm(imgp_i, proj, cv.NORM_L2SQR)
        N_i = len(imgp_i)
        per_view_rmse.append(float(np.sqrt(err_sq_i / N_i)))
        total_err_sq += err_sq_i
        total_pts += N_i
    global_rmse = float(np.sqrt(total_err_sq / total_pts))
    return per_view_rmse, global_rmse

def estimate_px_per_mm(imgpoints, pattern_size, square_mm):
    if not imgpoints: return None
    cols, rows = pattern_size
    deltas = []
    for corners in imgpoints:
        pts = corners.reshape(-1,2)
        # horizontal neighbors
        for r in range(rows):
            for c in range(cols-1):
                i, j = r*cols+c, r*cols+c+1
                deltas.append(np.linalg.norm(pts[j]-pts[i]))
        # vertical neighbors
        for r in range(rows-1):
            for c in range(cols):
                i, j = r*cols+c, (r+1)*cols+c
                deltas.append(np.linalg.norm(pts[j]-pts[i]))
    if not deltas: return None
    px_per_square = float(np.mean(deltas))
    return px_per_square / float(square_mm)

def enhance_gray(gray: np.ndarray, use_clahe=True) -> np.ndarray:
    # Equalize to improve corner contrast
    if use_clahe:
        clahe = cv.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        return clahe.apply(gray)
    else:
        return cv.equalizeHist(gray)

def try_detect_single(gray: np.ndarray,
                      pattern: Tuple[int,int],
                      criteria,
                      use_sb=True,
                      classic_flags=None) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Returns (found, corners_refined_or_sb)
    Handles both modern and older return signatures for findChessboardCornersSB.
    """
    if classic_flags is None:
        classic_flags = cv.CALIB_CB_ADAPTIVE_THRESH + cv.CALIB_CB_NORMALIZE_IMAGE

    # Prefer SB detector (OpenCV >= 4.5.1 typically)
    if use_sb and hasattr(cv, "findChessboardCornersSB"):
        try:
            ret = cv.findChessboardCornersSB(
                gray, pattern,
                flags=cv.CALIB_CB_EXHAUSTIVE | cv.CALIB_CB_NORMALIZE_IMAGE
            )
            ok = False
            corners = None
            if isinstance(ret, tuple) and len(ret) >= 2:
                ok, corners = bool(ret[0]), ret[1]
            elif ret is not None:
                # Some builds return just corners or None
                corners = ret
                ok = corners is not None and len(corners) > 0
            if ok:
                return True, corners
        except Exception:
            pass

    # Fallback: classic + subpix
    ok, corners = cv.findChessboardCorners(gray, pattern, flags=classic_flags)
    if not ok:
        return False, None
    corners_ref = cv.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
    return True, corners_ref

def detect_with_pyramid(gray: np.ndarray,
                        pattern: Tuple[int,int],
                        criteria,
                        use_sb=True,
                        scales=(1.0, 0.75, 0.5),
                        clahe_first=True) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Try multi-scale and enhancement to stabilize difficult detections.
    """
    for s in scales:
        g = gray if s == 1.0 else cv.resize(gray, None, fx=s, fy=s, interpolation=cv.INTER_AREA)

        g_enh = enhance_gray(g, use_clahe=clahe_first)
        ok, corners = try_detect_single(g_enh, pattern, criteria, use_sb=use_sb)
        if ok:
            if s != 1.0:
                corners = corners * (1.0 / s)
            return True, corners

        # Second attempt per scale: try without CLAHE (rare cases)
        g_no = cv.equalizeHist(g) if clahe_first else enhance_gray(g, use_clahe=True)
        ok2, corners2 = try_detect_single(g_no, pattern, criteria, use_sb=use_sb)
        if ok2:
            if s != 1.0:
                corners2 = corners2 * (1.0 / s)
            return True, corners2

    return False, None

def make_objp(pattern: Tuple[int,int], square_mm: float) -> np.ndarray:
    cols, rows = pattern
    objp = np.zeros((cols*rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] *= float(square_mm)
    return objp

def prune_outliers_by_rmse(objpoints, imgpoints, rvecs, tvecs, K, dist, used_files,
                           factor=2.0, abs_px=0.7):
    """
    Keep views whose per-image RMSE <= max(median*factor, abs_px).
    Returns pruned lists, indices kept/removed, per-view errors, and cutoff used.
    """
    per_view_rmse, _ = reprojection_errors(objpoints, imgpoints, rvecs, tvecs, K, dist)
    med = float(np.median(per_view_rmse))
    cutoff = max(med * factor, abs_px if abs_px is not None else 0.0)

    keep_idx = [i for i, e in enumerate(per_view_rmse) if e <= cutoff]
    drop_idx = [i for i in range(len(per_view_rmse)) if i not in keep_idx]

    obj_k = [objpoints[i] for i in keep_idx]
    img_k = [imgpoints[i] for i in keep_idx]
    files_k = [used_files[i] for i in keep_idx]

    return obj_k, img_k, files_k, keep_idx, drop_idx, per_view_rmse, cutoff

def main():
    ap = argparse.ArgumentParser(description="Robust chessboard calibration.")
    ap.add_argument("--images", type=str, default="data/calibration/images", help="Folder with calibration images")
    ap.add_argument("--out", type=str, default="data/calibration", help="Output folder (npz/json/overlays)")
    ap.add_argument("--square-mm", type=float, default=20.0, help="Checker square edge length in mm")
    ap.add_argument("--try-sizes", type=str, default="6x4",
                    help="Comma list of INNER-corner sizes to try, e.g. '6x5,7x9,9x7'. First working size/orientation is locked.")
    ap.add_argument("--cols", type=int, help="Fallback inner-corner columns (if --try-sizes not given)")
    ap.add_argument("--rows", type=int, help="Fallback inner-corner rows (if --try-sizes not given)")
    ap.add_argument("--alpha", type=float, default=0.0, help="Undistort alpha (0=crop, 1=keep all)")
    ap.add_argument("--min-views", type=int, default=8, help="Minimum successful views")
    ap.add_argument("--downscale", type=float, default=1.0, help="Downscale factor for detection only")
    ap.add_argument("--debug", action="store_true", help="Verbose logs")
    args = ap.parse_args()

    images_dir = Path(args.images)
    out_dir = Path(args.out)
    overlays_dir = out_dir / "overlays"
    failures_dir = out_dir / "failures"
    ensure_dir(out_dir); ensure_dir(overlays_dir); ensure_dir(failures_dir)

    images = find_images(images_dir)
    if not images:
        raise RuntimeError(f"No images found in {images_dir}")

    # -----------------------------
    # Hard-coded default: 8x6
    # -----------------------------
    candidates = [(6,4)]
    print(f"Using hard-coded pattern_size = {candidates[0]} (cols, rows)")

    # Criteria for sub-pixel refinement (classic path)
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 40, 1e-3)

    # Load first image to get size & basic checks
    sample0 = cv.imread(str(images[0]), cv.IMREAD_GRAYSCALE)
    if sample0 is None:
        raise RuntimeError(f"Could not read first image {images[0].name}")
    img_wh = (sample0.shape[1], sample0.shape[0])

    print(f"Found {len(images)} images | size={img_wh[0]}x{img_wh[1]}")
    print(f"Trying pattern sizes (inner corners): {candidates}")

    # State
    locked_pattern: Optional[Tuple[int,int]] = None
    objpoints: List[np.ndarray] = []
    imgpoints: List[np.ndarray] = []
    used_files: List[str] = []
    per_image_notes = []

    # Detection loop
    for p in images:
        color = cv.imread(str(p), cv.IMREAD_COLOR)
        if color is None:
            per_image_notes.append((p.name, "read_fail"))
            if args.debug: print("WARN read_fail", p.name)
            continue

        gray_full = cv.cvtColor(color, cv.COLOR_BGR2GRAY)

        # Check consistent image size
        if (gray_full.shape[1], gray_full.shape[0]) != img_wh:
            per_image_notes.append((p.name, "size_mismatch"))
            if args.debug: print("WARN size_mismatch", p.name)
            continue

        # Optional global downscale (for detection only)
        gray = gray_full if args.downscale == 1.0 else cv.resize(
            gray_full, None, fx=args.downscale, fy=args.downscale, interpolation=cv.INTER_AREA
        )

        tried_patterns = [locked_pattern] if locked_pattern else (
            candidates + [(b,a) for (a,b) in candidates if (b,a) not in candidates]
        )
        # If locked, try just that; else try each candidate and its transpose once.

        found = False
        sel_pattern = None
        sel_corners = None

        for pat in tried_patterns:
            if pat is None:
                continue
            ok, corners = detect_with_pyramid(
                gray, pat, criteria, use_sb=True, scales=(1.0, 0.75, 0.5), clahe_first=True
            )
            if not ok and not locked_pattern:
                # One more fallback: try transpose once
                alt = (pat[1], pat[0])
                if alt != pat:
                    ok2, corners2 = detect_with_pyramid(
                        gray, alt, criteria, use_sb=True, scales=(1.0, 0.75, 0.5), clahe_first=True
                    )
                    if ok2:
                        pat, corners, ok = alt, corners2, True
            if ok:
                if args.downscale != 1.0:
                    corners = corners * (1.0/args.downscale)
                sel_pattern = pat
                sel_corners = corners
                found = True
                break

        if not found:
            per_image_notes.append((p.name, "no_pattern"))
            if args.debug: print("no_pattern", p.name)
            # save a small failed preview
            fail_path = failures_dir / f"{p.stem}_fail.png"
            cv.imwrite(str(fail_path), color)
            continue

        if locked_pattern is None:
            locked_pattern = sel_pattern
            print(f"Locked pattern_size to {locked_pattern} (cols, rows)")

        # Ignore if detected with non-locked pattern after lock (dataset consistency)
        if sel_pattern != locked_pattern:
            per_image_notes.append((p.name, f"pattern_mismatch_detected_{sel_pattern}_locked_{locked_pattern}"))
            if args.debug: print("pattern_mismatch_skip", p.name)
            continue

        # Build objp for the locked pattern (once)
        if len(objpoints) == 0:
            objp = make_objp(locked_pattern, args.square_mm)

        objpoints.append(objp.copy())
        imgpoints.append(sel_corners)
        used_files.append(p.name)

        # Save overlay
        vis = color.copy()
        cv.drawChessboardCorners(vis, locked_pattern, sel_corners, True)
        out_vis = overlays_dir / f"{p.stem}_corners.png"
        cv.imwrite(str(out_vis), vis)
        per_image_notes.append((p.name, "ok"))

    if len(objpoints) < args.min_views:
        raise RuntimeError(
            f"Only {len(objpoints)} valid views; need >= {args.min_views}. "
            f"Tip: ensure the FULL {locked_pattern} inner-corner grid is visible and sharp."
        )

    # -------------------------
    # Initial calibration
    # -------------------------
    print(f"Calibrating on {len(objpoints)} views using pattern={locked_pattern}, square={args.square_mm} mm")
    rms, K, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, img_wh, None, None)
    print(f"OpenCV RMS from calibrateCamera (px): {rms:.4f}")
    per_view_rmse, global_rmse = reprojection_errors(objpoints, imgpoints, rvecs, tvecs, K, dist)
    print(f"Computed global RMSE (px): {global_rmse:.4f}")

    # -------------------------
    # Auto-prune loop
    # -------------------------
    round_idx = 0
    while round_idx < MAX_PRUNE_ROUNDS:
        obj_k, img_k, files_k, keep_idx, drop_idx, errs, cutoff = prune_outliers_by_rmse(
            objpoints, imgpoints, rvecs, tvecs, K, dist, used_files,
            factor=PRUNE_FACTOR, abs_px=ABS_CUTOFF
        )
        if len(drop_idx) == 0:
            print("No outliers to prune; stopping.")
            break
        if len(obj_k) < args.min_views:
            print(f"Pruning would reduce views to {len(obj_k)} < {args.min_views}; stopping.")
            break

        print(f"[Prune round {round_idx+1}] cutoff={cutoff:.3f} px | dropping {len(drop_idx)} of {len(errs)} views")
        # Recalibrate on kept set
        objpoints, imgpoints, used_files = obj_k, img_k, files_k
        rms, K, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, img_wh, None, None)
        per_view_rmse, global_rmse = reprojection_errors(objpoints, imgpoints, rvecs, tvecs, K, dist)
        print(f"  -> new RMS={rms:.4f}, new global RMSE={global_rmse:.4f} with {len(objpoints)} views")
        round_idx += 1

    # -------------------------
    # Save NPZ
    # -------------------------
    out_npz = out_dir / "calibration_data.npz"
    np.savez(
        out_npz,
        K=K, dist=dist, rvecs=rvecs, tvecs=tvecs, img_size=img_wh,
        pattern_size=np.array(locked_pattern), square_size_mm=float(args.square_mm),
        per_view_errors=np.array(per_view_rmse), images_used=np.array(used_files)
    )
    print("Saved calibration to:", out_npz)

    # -------------------------
    # Undistort a sample
    # -------------------------
    sample_path = images_dir / used_files[0]
    sample = cv.imread(str(sample_path), cv.IMREAD_COLOR)
    newK, roi = cv.getOptimalNewCameraMatrix(K, dist, img_wh, args.alpha)
    und = cv.undistort(sample, K, dist, None, newK)
    x, y, w, h = roi
    und_cropped = und[y:y+h, x:x+w] if w > 0 and h > 0 else und
    und_path = out_dir / "undistorted_sample.png"
    cv.imwrite(str(und_path), und_cropped)
    print("Undistorted sample saved to:", und_path)

    # -------------------------
    # px/mm estimate
    # -------------------------
    px_per_mm = estimate_px_per_mm(imgpoints, locked_pattern, args.square_mm)
    if px_per_mm:
        print(f"Estimated px_per_mm ≈ {px_per_mm:.4f}")

    # -------------------------
    # JSON report
    # -------------------------
    out_report = out_dir / "calibration_report.json"
    report = {
        "opencv_rms_px": float(rms),
        "mean_reprojection_error_px": float(global_rmse),
        "per_view_errors_px": per_view_rmse,
        "K": K.tolist(),
        "dist": dist.ravel().tolist(),
        "img_size": list(img_wh),
        "pattern_size": list(locked_pattern),
        "square_size_mm": float(args.square_mm),
        "images_used": used_files,
        "estimated_px_per_mm": None if px_per_mm is None else float(px_per_mm),
        "undistorted_sample": str(und_path),
        "notes": [{"file": n[0], "status": n[1]} for n in per_image_notes]
    }
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Wrote report:", out_report)

if __name__ == "__main__":
    main()
