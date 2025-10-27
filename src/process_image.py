#!/usr/bin/env python3
# ===========================================================
#  Seam center finder (vertical) using an AprilTag-anchored Y-band
#  — Reworked seam selection: robust pair scoring + profile check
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

import argparse, glob, csv, json
import numpy as np
import cv2
import math

# ------------------------- Basic I/O -------------------------

def safe_imread(fp: str):
    img = cv2.imread(fp, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        from PIL import Image, ImageFile; import io
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        with open(fp, "rb") as f: data = f.read()
        arr = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception:
        return None

def safe_undistort(img, K, dist, calib_size=None, keep_fov=True):
    h, w = img.shape[:2]
    Ks = K
    if calib_size is not None:
        sw, sh = calib_size; sx, sy = w/float(sw), h/float(sh)
        Ks = K.copy().astype(np.float64)
        Ks[0,0]*=sx; Ks[1,1]*=sy; Ks[0,2]*=sx; Ks[1,2]*=sy
    alpha = 1.0 if keep_fov else 0.0
    newK, _ = cv2.getOptimalNewCameraMatrix(Ks, dist, (w,h), alpha, (w,h))
    map1, map2 = cv2.initUndistortRectifyMap(Ks, dist, None, newK, (w,h), cv2.CV_16SC2)
    return cv2.remap(img, map1, map2, cv2.INTER_LINEAR)

# -------------------- AprilTag (minimal) ---------------------

def load_tag_detector(family: str):
    try:
        from pupil_apriltags import Detector
        det = Detector(families=family, nthreads=1, quad_decimate=1.0, quad_sigma=0.8,
                       refine_edges=True, decode_sharpening=0.25)
        return "pupil", det
    except Exception:
        try:
            import apriltag
            return "apriltag", apriltag.Detector(apriltag.DetectorOptions(families=family))
        except Exception:
            return None, None

def detect_tags(gray, family: str):
    backend, det = load_tag_detector(family)
    if det is None:
        print("ERROR: No AprilTag backend found (pip install pupil-apriltags or apriltag).")
        return []
    if backend == "pupil":
        res = det.detect(gray, estimate_tag_pose=False)
        return [{"id": int(r.tag_id),
                 "corners": np.array(r.corners, dtype=np.float32),
                 "center": (float(r.center[0]), float(r.center[1]))} for r in res]
    else:
        res = det.detect(gray)
        return [{"id": int(r.tag_id),
                 "corners": np.array(r.corners, dtype=np.float32),
                 "center": (float(r.center[0]), float(r.center[1]))} for r in res]

def homography_px_to_tagmm(tag_corners_px: np.ndarray, tag_size_mm: float) -> np.ndarray:
    S = float(tag_size_mm)
    tagXY = np.array([[0,0],[S,0],[S,S],[0,S]], dtype=np.float32)
    H, _ = cv2.findHomography(tag_corners_px.astype(np.float32), tagXY, method=0)
    return H

def apply_H(H, pts_xy):
    pts = np.hstack([pts_xy.astype(np.float64), np.ones((pts_xy.shape[0],1))])
    out = (H @ pts.T).T
    return out[:, :2] / out[:, 2:3]

# === NEW (minimal): px/mm from tag ===
def estimate_px_per_mm_from_tag(corners_px: np.ndarray, tag_size_mm: float) -> float:
    d01 = np.linalg.norm(corners_px[1]-corners_px[0])
    d12 = np.linalg.norm(corners_px[2]-corners_px[1])
    d23 = np.linalg.norm(corners_px[3]-corners_px[2])
    d30 = np.linalg.norm(corners_px[0]-corners_px[3])
    edge_px_mean = (d01+d12+d23+d30)/4.0
    return float(edge_px_mean)/float(tag_size_mm)

# -------------------- Overlay helpers -----------------------

def draw_translucent_polygon(img, poly_xy, color_bgr=(255,0,0), alpha=0.25, thickness=2):
    overlay = img.copy()
    poly = np.asarray(poly_xy, dtype=np.int32).reshape(-1,1,2)
    cv2.fillPoly(overlay, [poly], color_bgr)
    blended = cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0)
    cv2.polylines(blended, [poly], True, color_bgr, thickness, cv2.LINE_AA)
    return blended

def draw_infinite_line(overlay, point_xy, direction_u, color_bgr, thickness=2):
    h, w = overlay.shape[:2]
    P0 = np.array(point_xy, dtype=float)
    ux, uy = float(direction_u[0]), float(direction_u[1])
    ts = []
    if abs(ux) > 1e-9:
        t = (0 - P0[0]) / ux;    y = P0[1] + t*uy
        if 0 <= y < h: ts.append(t)
        t = ((w-1) - P0[0]) / ux; y = P0[1] + t*uy
        if 0 <= y < h: ts.append(t)
    if abs(uy) > 1e-9:
        t = (0 - P0[1]) / uy;    x = P0[0] + t*ux
        if 0 <= x < w: ts.append(t)
        t = ((h-1) - P0[1]) / uy; x = P0[0] + t*ux
        if 0 <= x < w: ts.append(t)
    if len(ts) < 2:
        return
    tmin, tmax = min(ts), max(ts)
    A = (int(round(P0[0] + tmin*ux)), int(round(P0[1] + tmin*uy)))
    B = (int(round(P0[0] + tmax*ux)), int(round(P0[1] + tmax*uy)))
    cv2.line(overlay, A, B, color_bgr, thickness, cv2.LINE_AA)

# ---------------------- Geometry bits -----------------------

def seg_angle_deg(x1,y1,x2,y2):
    return float((np.degrees(np.arctan2((y2-y1),(x2-x1))) + 360.0) % 180.0)

def parallelism_deg(a, b):
    return abs(((a-b+90) % 180) - 90)

def unit(vec):
    v = np.asarray(vec, dtype=float)
    n = np.linalg.norm(v)
    return v / (n if n > 1e-9 else 1.0)

def line_dir_and_norm(l):
    x1,y1,x2,y2,_,_ = l
    v = unit([x2-x1, y2-y1])
    n = np.array([v[1], -v[0]])
    return v, n

def project_interval_on_u(l, u):
    x1,y1,x2,y2,_,_ = l
    p1 = np.dot([x1,y1], u); p2 = np.dot([x2,y2], u)
    return (min(p1,p2), max(p1,p2))

def interval_overlap(a, b):
    lo = max(a[0], b[0]); hi = min(a[1], b[1])
    return max(0.0, hi - lo)

def signed_distance_point_to_line_n(p, l, n):
    x1,y1,_,_,_,_ = l
    A = np.array([x1,y1], float)
    return float(np.dot(n, (np.asarray(p, float) - A)))

# -------------------- Band masking via Tag ------------------

def tag_band_polygon_px(H_tag2px, u_min_mm, u_max_mm, v_min_mm, v_max_mm):
    """
    Build a rectangle in tag coordinates:
        u in [u_min_mm, u_max_mm], v in [v_min_mm, v_max_mm]
    and map it back to image pixels via H_tag2px.
    """
    tag_poly = np.array([
        [u_min_mm, v_min_mm],
        [u_max_mm, v_min_mm],
        [u_max_mm, v_max_mm],
        [u_min_mm, v_max_mm]
    ], dtype=np.float32)
    poly_px = apply_H(H_tag2px, tag_poly)
    return poly_px.astype(np.int32)

def mask_keep_polygon(img_bgr, poly_xy):
    h, w = img_bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    poly = np.asarray(poly_xy, dtype=np.int32).reshape(-1,1,2)
    cv2.fillPoly(mask, [poly], 255)
    out = img_bgr.copy()
    out[mask == 0] = 0
    return out

# ---------------------- Canny + Hough -----------------------

def auto_canny_thresholds(gray, lo_frac=0.33, hi_frac=0.66):
    v = float(np.median(gray))
    lo = int(max(5, (1.0 - lo_frac) * v))
    hi = int(min(255, (1.0 + hi_frac) * v))
    if hi < lo: hi = lo + 5
    return lo, hi

def find_vertical_lines(edges, min_len_px, ang_tol_deg, hough_threshold=60, max_gap_px=12):
    H, W = edges.shape[:2]
    hp = cv2.HoughLinesP(edges, 1.0, np.deg2rad(1.0),
                         threshold=int(hough_threshold), minLineLength=int(min_len_px), maxLineGap=int(max_gap_px))
    out = []
    if hp is not None:
        for x1,y1,x2,y2 in hp[:,0,:]:
            L = float(np.hypot(x2-x1, y2-y1))
            ang = seg_angle_deg(x1,y1,x2,y2)
            d = min(abs(ang-90.0), 180.0-abs(ang-90.0))
            if d <= ang_tol_deg:
                out.append((int(x1),int(y1),int(x2),int(y2),L,ang))
    return out

# --------------------- Intensity/profile utils ---------------

def sample_profile(gray, center_xy, normal_u, half_width_px, n_samples=41):
    """
    Sample a 1D intensity profile centered at center_xy along ±normal_u
    over total width = 2*half_width_px. Returns (positions, values).
    """
    cx, cy = float(center_xy[0]), float(center_xy[1])
    nx, ny = unit(normal_u)
    ts = np.linspace(-half_width_px, +half_width_px, int(n_samples))
    xs = cx + ts * nx
    ys = cy + ts * ny
    H, W = gray.shape[:2]
    xs_clamped = np.clip(xs, 0, W-1)
    ys_clamped = np.clip(ys, 0, H-1)
    vals = cv2.remap(gray, xs_clamped.astype(np.float32).reshape(1,-1),
                     ys_clamped.astype(np.float32).reshape(1,-1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return ts, vals.flatten()

def profile_symmetry_score(vals):
    """Higher is better for symmetric 'edge–valley–edge' shape."""
    n = len(vals)
    if n < 5: return 0.0
    mid = n//2
    left = vals[:mid]
    right = vals[-1:mid:-1] if (n % 2 == 1) else vals[::-1][:mid]
    # normalize to zero-mean unit-std to avoid brightness scale issues
    def znorm(v):
        v = v.astype(np.float32)
        s = v.std()
        if s < 1e-6: return v*0
        return (v - v.mean())/s
    lz, rz = znorm(left), znorm(right)
    corr = float(np.dot(lz, rz) / (np.linalg.norm(lz)*np.linalg.norm(rz) + 1e-6))
    # Encourage center to be darker than sides (valley)
    valley_bonus = float(np.clip((np.mean(left)+np.mean(right))/2.0 - np.mean(vals), -255, 255)) / 255.0
    return 0.7*corr + 0.3*valley_bonus


def profile_valley_strength(vals):
    """Measure valley depth between bright flanks; returns 0..1."""
    if len(vals) < 5:
        return 0.0
    v = vals.astype(np.float32)
    mid = len(v) // 2
    flank_width = max(1, mid // 4)
    left = v[:flank_width]
    right = v[-flank_width:] if flank_width > 0 else v[-1:]
    valley_slice = v[max(0, mid - flank_width):min(len(v), mid + flank_width + 1)]
    if valley_slice.size == 0:
        valley_slice = v[mid:mid+1]
    flank_left = float(left.mean()) if left.size else float(v[mid])
    flank_right = float(right.mean()) if right.size else float(v[mid])
    flank_mean = 0.5 * (flank_left + flank_right)
    valley_mean = float(valley_slice.mean())
    return max(0.0, (flank_mean - valley_mean) / 255.0)


def mean_gradient_along_line(gradmag, line, n_samples=64):
    """Average gradient magnitude sampled along a line segment."""
    x1, y1, x2, y2, _, _ = line
    count = max(2, int(n_samples))
    xs = np.linspace(x1, x2, count, dtype=np.float32)
    ys = np.linspace(y1, y2, count, dtype=np.float32)
    samples = cv2.remap(
        gradmag,
        xs.reshape(1, -1),
        ys.reshape(1, -1),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return float(samples.mean()) if samples.size else 0.0


# --------------------- Seam detection core ------------------


def detect_vertical_seam_in_band(
    img_bgr,
    band_poly_px,
    overlay_base=None,
    blur_ksize=3,
    canny_lo=None,
    canny_hi=None,
    min_line_frac=0.25,
    ang_tol_deg=6.0,
    min_overlap_frac=0.35,
    score_threshold=3.5,
    profile_half_width_px=18,
    profile_nsamples=41,
    gap_prior_px=None,
    gap_prior_tol_px=6.0,
):
    H_img, W_img = img_bgr.shape[:2]

    detect_img = mask_keep_polygon(img_bgr, band_poly_px)
    gray_src = cv2.cvtColor(detect_img, cv2.COLOR_BGR2GRAY)

    if np.count_nonzero(gray_src):
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray_src)
    else:
        gray_eq = gray_src

    gray = gray_eq
    if blur_ksize and blur_ksize >= 3 and blur_ksize % 2 == 1:
        gray = cv2.GaussianBlur(gray_eq, (blur_ksize, blur_ksize), 0)

    if canny_lo is None or canny_hi is None:
        lo_t, hi_t = auto_canny_thresholds(gray)
    else:
        lo_t, hi_t = int(canny_lo), int(canny_hi)
        if hi_t < lo_t:
            hi_t = lo_t + 5

    edges = cv2.Canny(gray, lo_t, hi_t, L2gradient=True)

    cdbg = {
        "low": lo_t,
        "high": hi_t,
        "edge_px": int(np.count_nonzero(edges)),
    }
    if gap_prior_px is not None:
        cdbg["gap_target_px"] = float(gap_prior_px)

    axis_len = H_img
    min_len_px = int(max(20, min_line_frac * axis_len))
    hough_threshold = max(30, int(0.55 * min_len_px))
    max_gap_px = max(12, int(0.035 * axis_len))

    raw_lines = find_vertical_lines(
        edges,
        min_len_px=min_len_px,
        ang_tol_deg=max(1.0, ang_tol_deg),
        hough_threshold=hough_threshold,
        max_gap_px=max_gap_px,
    )

    overlay = (overlay_base if overlay_base is not None else img_bgr).copy()

    out = {
        "detected": False,
        "cx_px": "",
        "cy_px": "",
        "angle_deg": "",
        "width_px": "",
        "midline_pts": None,
        "dir_u": None,
        "overlay": overlay,
        "edges": edges,
        "canny_dbg": cdbg,
    }

    if len(raw_lines) < 2:
        out["best_score"] = None
        return out

    par_tol_deg = max(1.5, ang_tol_deg * 0.6)
    nms_x_merge_px = max(6.0, 0.012 * W_img)
    nms_ang_deg = max(1.5, ang_tol_deg * 0.5)

    raw_lines = sorted(raw_lines, key=lambda t: (-t[4], round(t[5], 2)))

    merged = []
    for l in raw_lines:
        rx = 0.5 * (l[0] + l[2])
        ang = l[5]
        merged_into_existing = False
        for mi, m in enumerate(merged):
            mx = 0.5 * (m[0] + m[2])
            mang = m[5]
            if abs(rx - mx) <= nms_x_merge_px and abs(parallelism_deg(ang, mang)) <= nms_ang_deg:
                if m[4] < l[4]:
                    merged[mi] = l
                merged_into_existing = True
                break
        if not merged_into_existing:
            merged.append(l)
    lines = merged

    if len(lines) < 2:
        out["best_score"] = None
        return out

    gradx = cv2.Sobel(gray_eq, cv2.CV_32F, 1, 0, ksize=3)
    grady = cv2.Sobel(gray_eq, cv2.CV_32F, 0, 1, ksize=3)
    gradmag = cv2.magnitude(gradx, grady)
    grad_nonzero = gradmag[gradmag > 0]
    global_grad = float(grad_nonzero.mean()) if grad_nonzero.size else 0.0

    best = None

    def line_midpoint(l):
        return ((l[0] + l[2]) * 0.5, (l[1] + l[3]) * 0.5)

    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            l1, l2 = lines[i], lines[j]

            ang_mis = parallelism_deg(l1[5], l2[5])
            if ang_mis > par_tol_deg:
                continue

            u1, _ = line_dir_and_norm(l1)
            u2, _ = line_dir_and_norm(l2)
            dir_sum = u1 + u2
            u = unit(dir_sum) if np.linalg.norm(dir_sum) > 1e-6 else u1
            n = np.array([u[1], -u[0]])

            mid1 = line_midpoint(l1)
            mid2 = line_midpoint(l2)
            s1 = signed_distance_point_to_line_n(mid2, l1, n)
            s2 = signed_distance_point_to_line_n(mid1, l2, n)
            if (s1 * s2) >= 0.0:
                continue

            int1 = project_interval_on_u(l1, u)
            int2 = project_interval_on_u(l2, u)
            ov_len = interval_overlap(int1, int2)
            short_len = min(l1[4], l2[4])
            ov_frac = ov_len / (short_len + 1e-6)
            if ov_frac < min_overlap_frac:
                continue

            mx = (mid1[0] + mid2[0]) * 0.5
            my = (mid1[1] + mid2[1]) * 0.5
            _, prof = sample_profile(
                gray_eq,
                (mx, my),
                n,
                half_width_px=profile_half_width_px,
                n_samples=profile_nsamples,
            )
            sym = profile_symmetry_score(prof)
            valley = profile_valley_strength(prof)
            sep = abs(s1)

            grad_score = 0.0
            if global_grad > 0.0:
                line_grad = 0.5 * (
                    mean_gradient_along_line(gradmag, l1) +
                    mean_gradient_along_line(gradmag, l2)
                )
                grad_score = min(1.5, line_grad / (global_grad + 1e-6))

            len_score = (l1[4] + l2[4]) / (axis_len + 1e-6)
            overlap_score = ov_frac
            angle_score = max(0.0, 1.0 - ang_mis / max(par_tol_deg, 1e-6))
            sym_score = max(0.0, sym)
            valley_score = min(1.5, valley * 3.0)

            gap_bonus = 0.0
            gap_score = 0.0
            gap_diff = None
            if gap_prior_px is not None:
                tol = max(gap_prior_tol_px, 1.0)
                gap_diff = sep - gap_prior_px
                norm = gap_diff / tol
                if abs(norm) > 2.8:
                    continue
                gap_bonus = math.exp(-(norm ** 2))
                gap_score = 2.0 * gap_bonus - 1.0

            score = (
                1.3 * len_score +
                1.0 * overlap_score +
                0.9 * angle_score +
                1.1 * sym_score +
                1.0 * grad_score +
                0.8 * valley_score +
                1.2 * gap_score
            )

            components = {
                "length": float(len_score),
                "overlap": float(overlap_score),
                "parallel": float(angle_score),
                "sym": float(sym_score),
                "grad": float(grad_score),
                "valley": float(valley_score),
                "gap_bonus": float(gap_bonus),
                "gap_score": float(gap_score),
                "gap_diff_px": None if gap_diff is None else float(gap_diff),
            }

            if (best is None) or (score > best[0]):
                best = (
                    float(score),
                    components,
                    l1,
                    l2,
                    (float(mx), float(my)),
                    float(sep),
                    float(0.5 * (l1[5] + l2[5])),
                    u,
                    float(sym),
                    float(grad_score),
                    float(valley_score),
                    float(ov_frac),
                    float(ang_mis),
                    float(gap_score),
                    float(gap_bonus),
                    None if gap_diff is None else float(gap_diff),
                )

    for l in lines:
        cv2.line(overlay, (l[0], l[1]), (l[2], l[3]), (0, 0, 255), 1, cv2.LINE_AA)

    if best is None:
        out["best_score"] = None
        return out

    score, components, l1, l2, (mx, my), sep, ang, u, sym, grad_score, valley_score, ov_frac, ang_mis, gap_score, gap_bonus, gap_diff = best
    cdbg["best_score"] = round(score, 2)
    cdbg["gap_diff_px"] = gap_diff if gap_prior_px is not None else None
    out["best_score"] = float(score)
    out["best_score_components"] = components

    if score < score_threshold:
        return out

    cv2.line(overlay, (l1[0], l1[1]), (l1[2], l1[3]), (80, 220, 80), 2, cv2.LINE_AA)
    cv2.line(overlay, (l2[0], l2[1]), (l2[2], l2[3]), (80, 220, 80), 2, cv2.LINE_AA)

    draw_infinite_line(overlay, (mx, my), u, (0, 255, 255), thickness=2)
    cv2.drawMarker(overlay, (int(mx), int(my)), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)

    text_x = int(mx) + 8
    text_y = int(my) - 8
    line1 = f"w={sep:.1f}px ang={ang:.1f}deg S={score:.2f} sym={sym:.2f} grad={grad_score:.2f} val={valley_score:.2f}"
    cv2.putText(overlay, line1, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(overlay, line1, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    line2 = f"cx={mx:.1f}px cy={my:.1f}px"
    cv2.putText(overlay, line2, (text_x, text_y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(overlay, line2, (text_x, text_y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    if gap_prior_px is not None:
        line3 = f"gap?={(sep - gap_prior_px):+.1f}px tgt={gap_prior_px:.1f}px"
        cv2.putText(overlay, line3, (text_x, text_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(overlay, line3, (text_x, text_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    midline_pts = (
        ((l1[0] + l2[0]) / 2.0, (l1[1] + l2[1]) / 2.0),
        ((l1[2] + l2[2]) / 2.0, (l1[3] + l2[3]) / 2.0),
    )

    out.update({
        "detected": True,
        "cx_px": float(mx),
        "cy_px": float(my),
        "angle_deg": float(ang),
        "width_px": float(sep),
        "midline_pts": midline_pts,
        "dir_u": u,
        "overlay": overlay,
        "edges": edges,
        "canny_dbg": cdbg,
        "score": float(score),
        "score_components": components,
        "quality": {
            "sym": float(sym),
            "grad": float(grad_score),
            "valley": float(valley_score),
            "overlap": float(ov_frac),
            "parallel_mis_deg": float(ang_mis),
            "gap_score": float(gap_score),
            "gap_bonus": float(gap_bonus),
            "gap_diff_px": None if gap_diff is None else float(gap_diff),
            "gap_target_px": None if gap_prior_px is None else float(gap_prior_px),
        },
    })
    return out

# ---------------------------- Main --------------------------


def main():
    ap = argparse.ArgumentParser(description="Tag-anchored Y-band seam finder (vertical seam)")
    ap.add_argument("--images", required=True, help="Glob of input images, e.g. runs/.../raw/*.jpg")
    ap.add_argument("--calib", required=True, help="Path to calibration_data.npz (K, dist, optional img_size)")
    ap.add_argument("--out-dir", default="out_run")

    ap.add_argument("--family", default="tag36h11")
    ap.add_argument("--ref-id", type=int, default=None, help="Prefer this tag id if present")
    ap.add_argument("--tag-size-mm", type=float, required=True, help="AprilTag outer black square size (mm)")

    ap.add_argument("--skip-undistort", action="store_true")  # kept; unused
    ap.add_argument("--keep-fov", action="store_true")
    ap.add_argument("--h-min-mm", type=float, default=None, help="Left (min) U in tag-mm to KEEP (horizontal clamp).")
    ap.add_argument("--h-max-mm", type=float, default=None, help="Right (max) U in tag-mm to KEEP (horizontal clamp).")
    ap.add_argument("--v-min-mm", type=float, required=True, help="Lower Y (mm) in tag coords to *keep*")
    ap.add_argument("--v-max-mm", type=float, required=True, help="Upper Y (mm) in tag coords to *keep*")
    ap.add_argument("--band-span-u-mm", type=float, default=4000.0, help="Span in tag-X")

    # === existing: we also use this as an optional prior for reporting (csv only here)
    ap.add_argument("--expected-gap-mm", type=float, default=None)



    ap.add_argument("--blur-ksize", type=int, default=3, help="Odd Gaussian blur kernel size for pre-filtering (set 0 to skip).")
    ap.add_argument("--canny-lo", type=int, default=None, help="Lower Canny edge threshold (auto if omitted).")
    ap.add_argument("--canny-hi", type=int, default=None, help="Upper Canny edge threshold (auto if omitted).")
    ap.add_argument("--min-line-frac", type=float, default=0.20, help="Fraction of image height used as minimum Hough line length.")
    ap.add_argument("--ang-tol-deg", type=float, default=6.0, help="Maximum deviation from vertical for candidate lines.")
    ap.add_argument("--min-overlap-frac", type=float, default=0.35, help="Minimum overlap along seam direction between paired lines.")
    ap.add_argument("--score-threshold", type=float, default=3.5, help="Minimum combined score required to accept a seam.")
    ap.add_argument("--profile-half-width-px", type=int, default=18, help="Half-width (px) for the cross-seam intensity profile.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = out_dir / "overlays"; overlays_dir.mkdir(exist_ok=True)
    edges_dir = out_dir / "edges"; edges_dir.mkdir(exist_ok=True)

    cal = np.load(args.calib)
    K = cal.get("K"); dist = cal.get("dist")
    calib_size = tuple(map(int, cal.get("img_size"))) if cal.get("img_size") is not None else None

    files = sorted(glob.glob(args.images))
    if not files:
        print("No images matched:", args.images); return

    # === CSV: EXACT schema requested ===
    csv_path = out_dir / "frames.csv"
    fields = ["filename","tag_id","cx_px","cy_px","angle_deg","width_px",
              "cx_mm","cy_mm","angle_deg_w","width_mm",
              "notes","gt_gap_mm","est_gap_px","canny_lo","canny_hi","edge_px"]
    w = csv.DictWriter(open(csv_path, "w", newline="", encoding="utf-8"), fieldnames=fields)
    w.writeheader()

    for idx, fp in enumerate(files, 1):
        img0 = safe_imread(fp)
        if img0 is None:
            print("WARN unreadable:", fp)
            row = {"filename": Path(fp).name, "tag_id": -1, "notes": "io_error"}
            for k in fields: row.setdefault(k,"")
            w.writerow(row); continue

        # Always undistort
        img = safe_undistort(img0, K, dist, calib_size=calib_size, keep_fov=args.keep_fov)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        tags = detect_tags(gray, args.family)
        tag = None
        if tags:
            if args.ref_id is not None:
                for t in tags:
                    if t["id"] == args.ref_id: tag = t; break
            tag = tag or tags[0]

        overlay = img.copy()

        if tag is None:
            print(f"[{idx}] No AprilTag found; writing fallback edges only.")
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if args.blur_ksize and args.blur_ksize >= 3 and args.blur_ksize % 2 == 1:
                g = cv2.GaussianBlur(g, (args.blur_ksize, args.blur_ksize), 0)
            if args.canny_lo is None or args.canny_hi is None:
                lo, hi = auto_canny_thresholds(g)
            else:
                lo, hi = int(args.canny_lo), int(args.canny_hi)
            edges = cv2.Canny(g, lo, hi, L2gradient=True)
            cv2.imwrite(str((edges_dir / f"{Path(fp).stem}_edges.png")), edges)
            cv2.imwrite(str((overlays_dir / f"{Path(fp).stem}_ov.png")), overlay)
            w.writerow({
                "filename": Path(fp).name, "tag_id": -1,
                "cx_px":"", "cy_px":"", "angle_deg":"", "width_px":"",
                "cx_mm":"", "cy_mm":"", "angle_deg_w":"", "width_mm":"",
                "notes":"no_tag",
                "gt_gap_mm": args.expected_gap_mm if args.expected_gap_mm is not None else "",
                "est_gap_px": "",
                "canny_lo":lo, "canny_hi":hi, "edge_px":int(np.count_nonzero(edges))
            })
            continue

        overlay = draw_translucent_polygon(overlay, tag["corners"], color_bgr=(255,0,0), alpha=0.20, thickness=2)
        cc = tuple(map(int, tag["center"])); cv2.drawMarker(overlay, cc, (255,0,0), cv2.MARKER_CROSS, 14, 2)

        try:
            H_px2tag = homography_px_to_tagmm(tag["corners"], args.tag_size_mm)
            H_tag2px = np.linalg.inv(H_px2tag)
        except Exception as e:
            print(f"[{idx}] homography failed: {e}")
            cv2.imwrite(str((overlays_dir / f"{Path(fp).stem}_ov.png")), overlay)
            w.writerow({
                "filename": Path(fp).name, "tag_id": tag["id"],
                "cx_px":"", "cy_px":"", "angle_deg":"", "width_px":"",
                "cx_mm":"", "cy_mm":"", "angle_deg_w":"", "width_mm":"",
                "notes":"homography_fail",
                "gt_gap_mm": args.expected_gap_mm if args.expected_gap_mm is not None else "",
                "est_gap_px": "",
                "canny_lo":"", "canny_hi":"", "edge_px":""
            })
            continue

        # est_gap_px from tag scale (even if no seam later)
        px_per_mm = estimate_px_per_mm_from_tag(tag["corners"], args.tag_size_mm)
        gt_gap_mm = args.expected_gap_mm if args.expected_gap_mm is not None else None
        est_gap_px = round(gt_gap_mm * px_per_mm, 3) if gt_gap_mm is not None else ""

        # Decide horizontal (u) limits
        u_min = -float(args.band_span_u_mm) if args.h_min_mm is None else float(args.h_min_mm)
        u_max =  float(args.band_span_u_mm) if args.h_max_mm is None else float(args.h_max_mm)

        # Build (u,v) band polygon
        band_poly_px = tag_band_polygon_px(
            H_tag2px,
            u_min_mm=u_min, u_max_mm=u_max,
            v_min_mm=float(args.v_min_mm), v_max_mm=float(args.v_max_mm)
        )


        gap_prior_px = est_gap_px if isinstance(est_gap_px, (int, float)) else None
        gap_prior_tol_px = max(4.0, px_per_mm * 0.35) if gap_prior_px is not None else 6.0

        det = detect_vertical_seam_in_band(
            img_bgr=img,
            band_poly_px=band_poly_px,
            overlay_base=overlay,
            blur_ksize=args.blur_ksize,
            canny_lo=args.canny_lo,
            canny_hi=args.canny_hi,
            min_line_frac=args.min_line_frac,
            ang_tol_deg=args.ang_tol_deg,
            min_overlap_frac=args.min_overlap_frac,
            score_threshold=args.score_threshold,
            profile_half_width_px=args.profile_half_width_px,
            gap_prior_px=gap_prior_px,
            gap_prior_tol_px=gap_prior_tol_px,
        )

        cdbg = det.get("canny_dbg", {})
        dbg_txt = f"Canny lo/hi: {cdbg.get('low','-')}/{cdbg.get('high','-')}  edges: {cdbg.get('edge_px','-')}"

        best_score = det.get("score", det.get("best_score"))
        if isinstance(best_score, (int, float)):
            dbg_txt += f"  score:{best_score:.2f}"
        cv2.putText(det["overlay"], dbg_txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0),3, cv2.LINE_AA)
        cv2.putText(det["overlay"], dbg_txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255),1, cv2.LINE_AA)

        stem = Path(fp).stem
        cv2.imwrite(str((overlays_dir / f"{stem}_ov.png")), det["overlay"])
        if det.get("edges") is not None:
            cv2.imwrite(str((edges_dir / f"{stem}_edges.png")), det["edges"])

        # Defaults for mm outputs
        cx_mm = cy_mm = angle_deg_w = width_mm = ""

        if det.get("detected") and det.get("midline_pts") is not None:
            try:
                c_mm = apply_H(H_px2tag, np.array([[det["cx_px"], det["cy_px"]]], dtype=float))[0]
                cx_mm, cy_mm = float(c_mm[0]), float(c_mm[1])
            except Exception:
                cx_mm = cy_mm = ""
            try:
                pA, pB = det["midline_pts"]
                AB_mm = apply_H(H_px2tag, np.array([[pA[0],pA[1]],[pB[0],pB[1]]], dtype=float))
                dx_mm, dy_mm = AB_mm[1,0]-AB_mm[0,0], AB_mm[1,1]-AB_mm[0,1]
                angle_deg_w = float((np.degrees(np.arctan2(dy_mm, dx_mm)) % 180.0))
                px_len = float(np.hypot(pB[0]-pA[0], pB[1]-pA[1]))
                mm_len = float(np.hypot(dx_mm, dy_mm))
                scale_mm_per_px = (mm_len/px_len) if px_len > 1e-6 else None
                if scale_mm_per_px is not None and det["width_px"] != "":
                    width_mm = float(det["width_px"]) * scale_mm_per_px
            except Exception:
                angle_deg_w = width_mm = ""

        w.writerow({
            "filename": Path(fp).name,
            "tag_id": tag["id"],
            "cx_px": "" if det["cx_px"]=="" else round(det["cx_px"],2),
            "cy_px": "" if det["cy_px"]=="" else round(det["cy_px"],2),
            "angle_deg": "" if det["angle_deg"]=="" else round(det["angle_deg"],2),
            "width_px": "" if det["width_px"]=="" else round(det["width_px"],2),
            "cx_mm": "" if cx_mm=="" else round(cx_mm,3),
            "cy_mm": "" if cy_mm=="" else round(cy_mm,3),
            "angle_deg_w": "" if angle_deg_w=="" else round(angle_deg_w,2),
            "width_mm": "" if width_mm=="" else round(width_mm,3),
            "notes": "" if det["detected"] else "no_seam",
            "gt_gap_mm": gt_gap_mm if gt_gap_mm is not None else "",
            "est_gap_px": est_gap_px,
            "canny_lo": cdbg.get("low",""),
            "canny_hi": cdbg.get("high",""),
            "edge_px": cdbg.get("edge_px",""),
        })

    print(json.dumps({"total_images": len(files),
                      "csv": str(csv_path),
                      "overlays_dir": str(overlays_dir),
                      "edges_dir": str(edges_dir)}, indent=2))

# ---------------------- CLI stub (same vibe) -----------------

if __name__ == "__main__":
    RUN_ID = "9_al_smooth_flat_butt_2mm"
    CALIB  = "data/calibration/calibration_data.npz"
    OUTDIR = f"runs/{RUN_ID}"

    import sys
    sys.argv = [
        "process_image_tagband.py",
        "--images", f"runs/{RUN_ID}/raw/*.jpg",
        "--calib", CALIB,
        "--tag-size-mm", "40",
        "--family", "tag36h11",
        "--out-dir", OUTDIR,

        "--keep-fov",

        "--v-min-mm", "-100",
        "--v-max-mm", "100",
        "--h-min-mm", "-100",
        "--h-max-mm", "100",
        "--band-span-u-mm", "4000",

        # expected gap used only for CSV (and optional prior if we enable later)
        "--expected-gap-mm", "1",


# ---- detection tuning ----
"--blur-ksize", "3",        #loosen to 5 to help with noise
"--canny-lo", "50",         # tighten to 20 to reduce clutter
"--canny-hi", "180",        # tighten to 160 to reduce clutter
"--min-line-frac", "0.02",  # loosen to 0.08 to help with short lines
"--ang-tol-deg", "8",      # loosen to 12 deg to help with slanted lines
"--min-overlap-frac", "0.10", #lower to 0.25 to help with partial occlusion
"--score-threshold", "2",     #lower to 3.2 to help with weak seams
"--profile-half-width-px", "24", # increase to 24 to capture wider profiles
    ]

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

    main()