#!/usr/bin/env python3
"""Compare a CAD instance mask with a photograph of the assembled part.

This is a baseline demonstration, not a production inspection system. It uses
feature matching to register the CAD render to the photo, then scores whether
the projected silhouette boundary of each labeled CAD part has image-edge
support in the photograph.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class PartResult:
    name: str
    pixel_value: int
    status: str
    boundary_support: float
    template_support: float
    combined_support: float
    mask_pixels: int


def load_parts(json_path: Path, mask_path: Path) -> list[tuple[str, int]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    # Supplied maps are keyed by mask filename. Also accept a bare list for
    # students who use a simplified version of the stated schema.
    records: Any
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        records = data.get(mask_path.name)
        if records is None and len(data) == 1:
            records = next(iter(data.values()))
    else:
        records = None
    if not isinstance(records, list):
        raise ValueError(
            f"Could not find a part list for {mask_path.name!r} in {json_path.name}"
        )
    parts = []
    for row in records:
        if not isinstance(row, dict) or "Name" not in row:
            continue
        value = row.get("StencilValue", row.get("PixelValue"))
        if value is None:
            continue
        parts.append((str(row["Name"]), int(value)))
    if not parts:
        raise ValueError("No parts with Name and StencilValue/PixelValue were found")
    return parts


def read_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def read_labels(path: Path) -> np.ndarray:
    """Read the supplied 24-bit masks where StencilValue is stored in red."""
    rgb = read_rgb(path)
    if np.any(rgb[:, :, 1:] != 0):
        # Some exports put the value in a grayscale channel instead.
        return rgb[:, :, 0] if np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) else rgb.max(axis=2)
    return rgb[:, :, 0]


def register_by_silhouette(
    labels: np.ndarray, real_rgb: np.ndarray, max_side: int = 600
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align the CAD foreground outline to photo edges using a similarity transform.

    This fallback is useful for CAD renders and photos that share few local
    textures. It assumes their views are close and estimates scale, rotation,
    and translation from the outer assembly contour.
    """
    height_c, width_c = labels.shape
    height_r, width_r = real_rgb.shape[:2]
    scale_c = min(1.0, max_side / max(height_c, width_c))
    scale_r = min(1.0, max_side / max(height_r, width_r))
    size_c = (max(1, round(width_c * scale_c)), max(1, round(height_c * scale_c)))
    size_r = (max(1, round(width_r * scale_r)), max(1, round(height_r * scale_r)))
    small_labels = cv2.resize(labels, size_c, interpolation=cv2.INTER_NEAREST)
    real_gray = cv2.cvtColor(real_rgb, cv2.COLOR_RGB2GRAY)
    small_real = cv2.resize(real_gray, size_r, interpolation=cv2.INTER_AREA)
    binary = (small_labels > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError("The CAD mask contains no foreground silhouette")
    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    # Keep the objective small enough for a fast grid search on large source images.
    stride = max(1, len(contour) // 180)
    contour = contour[::stride]
    edges = cv2.Canny(cv2.GaussianBlur(small_real, (5, 5), 1.0), 35, 110)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    target_h, target_w = small_real.shape
    center = np.array([(contour[:, 0].min() + contour[:, 0].max()) / 2,
                       (contour[:, 1].min() + contour[:, 1].max()) / 2], dtype=np.float32)
    centered = contour - center
    shifts = np.array(
        [(x, y) for y in range(-int(target_h * .12), int(target_h * .12) + 1, 3)
         for x in range(-int(target_w * .12), int(target_w * .12) + 1, 3)],
        dtype=np.float32,
    )

    def search(scales: np.ndarray, angles: list[int], origins: np.ndarray) -> tuple[float, tuple[float, int, float, float]]:
        best_score = float("inf")
        best_transform = (1.0, 0, 0.0, 0.0)
        for factor in scales:
            for degrees in angles:
                radians = np.deg2rad(degrees)
                matrix = factor * np.array([[np.cos(radians), -np.sin(radians)],
                                            [np.sin(radians), np.cos(radians)]], dtype=np.float32)
                rotated = centered @ matrix.T + center
                points = np.rint(rotated[None, :, :] + origins[:, None, :]).astype(np.int32)
                valid = ((points[:, :, 0] >= 0) & (points[:, :, 0] < target_w) &
                         (points[:, :, 1] >= 0) & (points[:, :, 1] < target_h))
                in_frame = valid.mean(axis=1)
                distances = distance[
                    points[:, :, 1].clip(0, target_h - 1),
                    points[:, :, 0].clip(0, target_w - 1),
                ]
                scores = np.where(valid, distances, 20.0).mean(axis=1)
                scores[in_frame < .85] = 20.0
                index = int(scores.argmin())
                if scores[index] < best_score:
                    best_score = float(scores[index])
                    best_transform = (float(factor), int(degrees), float(origins[index, 0]), float(origins[index, 1]))
        return best_score, best_transform

    coarse_scales = np.arange(.84, 1.161, .04)
    coarse_angles = list(range(-8, 9, 4))
    score, (factor, degrees, tx, ty) = search(coarse_scales, coarse_angles, shifts)
    fine_shifts = np.array([(x, y) for y in np.arange(ty - 6, ty + 6.1, 1)
                            for x in np.arange(tx - 6, tx + 6.1, 1)], dtype=np.float32)
    score, (factor, degrees, tx, ty) = search(
        np.arange(max(.65, factor - .04), min(1.36, factor + .041), .01),
        list(range(max(-15, degrees - 4), min(15, degrees + 4) + 1)),
        fine_shifts,
    )
    if score > 5.0:
        raise RuntimeError(f"Silhouette alignment is weak (mean edge distance {score:.1f} px)")

    angle = np.deg2rad(degrees)
    linear = factor * np.array([[np.cos(angle), -np.sin(angle)],
                                [np.sin(angle), np.cos(angle)]], dtype=np.float64)
    # Translation is expressed relative to the contour center in the resized images.
    translation_small = np.array([tx, ty], dtype=np.float64) + center - linear @ center
    h_small = np.eye(3, dtype=np.float64)
    h_small[:2, :2] = linear
    h_small[:2, 2] = translation_small
    h = np.diag([1 / scale_r, 1 / scale_r, 1.0]) @ h_small @ np.diag([scale_c, scale_c, 1.0])
    return h, {"method": "silhouette_similarity", "mean_outline_distance_work_px": score,
               "work_image_long_side": max_side,
               "scale": factor, "rotation_degrees": degrees, "translation_small_px": [tx, ty]}


def register(cad_rgb: np.ndarray, real_rgb: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Return a CAD-to-real transform with diagnostics, falling back to silhouette alignment."""
    cad_gray = cv2.cvtColor(cad_rgb, cv2.COLOR_RGB2GRAY)
    real_gray = cv2.cvtColor(real_rgb, cv2.COLOR_RGB2GRAY)
    # Downscale for fast, stable feature matching; scale the resulting matrix
    # back into full-resolution image coordinates afterwards.
    max_side = 1600
    scale_cad = min(1.0, max_side / max(cad_gray.shape))
    scale_real = min(1.0, max_side / max(real_gray.shape))
    csmall = cv2.resize(cad_gray, None, fx=scale_cad, fy=scale_cad)
    rsmall = cv2.resize(real_gray, None, fx=scale_real, fy=scale_real)

    detector = cv2.ORB_create(nfeatures=10000, scaleFactor=1.2, nlevels=8)
    kp_c, desc_c = detector.detectAndCompute(csmall, None)
    kp_r, desc_r = detector.detectAndCompute(rsmall, None)
    if desc_c is not None and desc_r is not None:
        matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_c, desc_r, k=2)
        good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
        if len(good) >= 8:
            src = np.float32([kp_c[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp_r[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            h_small, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
            if h_small is not None and inlier_mask is not None:
                inliers = int(inlier_mask.sum())
                fraction = inliers / max(1, len(good))
                if inliers >= 8 and fraction >= 0.08:
                    h = np.diag([1 / scale_real, 1 / scale_real, 1.0]) @ h_small @ np.diag([scale_cad, scale_cad, 1.0])
                    return h, {"method": "orb_homography", "matches": len(good), "inliers": inliers,
                               "inlier_fraction": fraction}
    # ORB often finds too few shared points across a CAD render/photo pair.
    return register_by_silhouette(labels, real_rgb)


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    binary = mask.astype(np.uint8)
    eroded = cv2.erode(binary, np.ones((3, 3), np.uint8), iterations=1)
    return (binary > 0) & (eroded == 0)


def score_parts(
    cad_rgb: np.ndarray,
    labels: np.ndarray,
    parts: list[tuple[str, int]],
    homography: np.ndarray,
    real_rgb: np.ndarray,
    min_area: int,
    present_threshold: float,
    absent_threshold: float,
    edge_tolerance: float,
) -> tuple[list[PartResult], np.ndarray]:
    height, width = real_rgb.shape[:2]
    max_side = 1600
    scale_cad = min(1.0, max_side / max(labels.shape))
    scale_real = min(1.0, max_side / max(height, width))
    cad_size = (max(1, round(labels.shape[1] * scale_cad)), max(1, round(labels.shape[0] * scale_cad)))
    real_size = (max(1, round(width * scale_real)), max(1, round(height * scale_real)))
    small_labels = cv2.resize(labels, cad_size, interpolation=cv2.INTER_NEAREST)
    small_cad = cv2.resize(cad_rgb, cad_size, interpolation=cv2.INTER_AREA)
    small_real = cv2.resize(real_rgb, real_size, interpolation=cv2.INTER_AREA)
    h_small = np.diag([scale_real, scale_real, 1.0]) @ homography @ np.diag([1 / scale_cad, 1 / scale_cad, 1.0])
    small_warped = cv2.warpPerspective(
        small_labels, h_small, real_size, flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    cad_gray = cv2.cvtColor(small_cad, cv2.COLOR_RGB2GRAY)
    cad_edges = cv2.Canny(cv2.GaussianBlur(cad_gray, (5, 5), 1.2), 45, 130) > 0
    gray = cv2.cvtColor(small_real, cv2.COLOR_RGB2GRAY)
    # Work at a reduced resolution after a small blur to limit texture noise
    # on painted/rough surfaces while keeping small components measurable.
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.2), 45, 130) > 0
    # Distance to the nearest observed photo edge, measured in photo pixels.
    distance = cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 3)
    tolerance_small = max(1.5, edge_tolerance * scale_real)
    area_by_value = np.bincount(labels.ravel(), minlength=256)
    results: list[PartResult] = []
    for name, value in parts:
        cad_mask = small_labels == value
        area = int(area_by_value[value])
        if area == 0:
            results.append(PartResult(name, value, "uncertain", 0.0, 0.0, 0.0, 0))
            continue
        boundary = mask_boundary(cad_mask)
        warped_boundary = cv2.warpPerspective(
            boundary.astype(np.uint8), h_small, real_size,
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        ) > 0
        projected_area = int((small_warped == value).sum())
        edge_pixels = int(warped_boundary.sum())
        if area < min_area or projected_area < 3 or edge_pixels < 3:
            results.append(PartResult(name, value, "uncertain", 0.0, 0.0, 0.0, area))
            continue
        boundary_distances = distance[warped_boundary]
        boundary_support = float(np.mean(boundary_distances <= tolerance_small)) if boundary_distances.size else 0.0
        # Compare rendered CAD edges inside this instance and a narrow rim
        # around it. This helps distinguish an empty hole from the expected
        # component outline, where the hole rim alone can fool a silhouette test.
        local_cad_edges = cad_edges & (cv2.dilate(cad_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        cy, cx = np.where(local_cad_edges)
        template_support = 0.0
        if len(cx) >= 8:
            points = np.stack([cx, cy], axis=1).astype(np.float32).reshape(-1, 1, 2)
            projected = cv2.perspectiveTransform(points, h_small).reshape(-1, 2)
            px = np.rint(projected[:, 0]).astype(int)
            py = np.rint(projected[:, 1]).astype(int)
            inside = (px >= 0) & (px < real_size[0]) & (py >= 0) & (py < real_size[1])
            if np.any(inside):
                template_distances = distance[py[inside], px[inside]]
                template_support = float(np.mean(template_distances <= tolerance_small))
        support = 0.5 * boundary_support + 0.5 * template_support
        # Low support is evidence of a missing part only if enough of its
        # expected boundary is visible in the photo frame.
        expected_area = int(cad_mask.sum()) * max(0.01, abs(np.linalg.det(h_small[:2, :2])))
        frame_coverage = projected_area / max(1.0, expected_area)
        if frame_coverage < 0.20:
            status = "uncertain"
        elif support >= present_threshold:
            status = "present"
        elif support <= absent_threshold:
            status = "absent"
        else:
            status = "uncertain"
        results.append(PartResult(name, value, status, boundary_support, template_support, support, area))
    warped_labels = cv2.warpPerspective(
        labels, homography, (width, height), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return results, warped_labels


def paint_overlay(rgb: np.ndarray, labels: np.ndarray, results: list[PartResult], alpha: float = 0.42) -> np.ndarray:
    color = {"present": np.array([35, 205, 105]), "absent": np.array([245, 65, 65]), "uncertain": np.array([250, 190, 45])}
    lookup = np.zeros((256, 3), dtype=np.uint8)
    for result in results:
        lookup[result.pixel_value] = color[result.status]
    active = labels > 0
    out = rgb.astype(np.float32).copy()
    out[active] = (1 - alpha) * out[active] + alpha * lookup[labels[active]]
    canvas = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    # Place one status tag near each visible part centroid, nudging tags apart
    # when several components occupy the same fastener.
    try:
        font = ImageFont.truetype("arial.ttf", max(16, rgb.shape[1] // 180))
    except OSError:
        font = ImageFont.load_default()
    ys, xs = np.nonzero(labels)
    values = labels[ys, xs]
    counts = np.bincount(values, minlength=256)
    mean_x = np.bincount(values, weights=xs, minlength=256)
    mean_y = np.bincount(values, weights=ys, minlength=256)
    occupied: list[tuple[int, int, int, int]] = []
    offsets = [(0, 0)]
    for radius in range(28, 337, 28):
        offsets.extend([(radius, 0), (radius, radius), (0, radius), (-radius, radius),
                        (-radius, 0), (-radius, -radius), (0, -radius), (radius, -radius)])
    for result in results:
        if counts[result.pixel_value] == 0:
            continue
        center_x = int(mean_x[result.pixel_value] / counts[result.pixel_value])
        center_y = int(mean_y[result.pixel_value] / counts[result.pixel_value])
        text = f"{result.pixel_value}: {result.status}"
        chosen = None
        for dx, dy in offsets:
            x, y = center_x + dx, center_y + dy
            box = draw.textbbox((x, y), text, font=font, anchor="mm")
            box = (box[0] - 5, box[1] - 3, box[2] + 5, box[3] + 3)
            if all(box[2] < other[0] or box[0] > other[2] or box[3] < other[1] or box[1] > other[3]
                   for other in occupied):
                chosen = (x, y, box)
                break
        if chosen is None:
            x, y = center_x, center_y
            box = draw.textbbox((x, y), text, font=font, anchor="mm")
            chosen = (x, y, (box[0] - 5, box[1] - 3, box[2] + 5, box[3] + 3))
        x, y, box = chosen
        if (x, y) != (center_x, center_y):
            draw.line((center_x, center_y, x, y), fill="white", width=3)
        tag_color = tuple(int(v) for v in color[result.status])
        draw.rounded_rectangle(box, radius=6, fill=tag_color, outline="white", width=2)
        draw.text((x, y), text, fill="black", font=font, anchor="mm")
        occupied.append(box)
    return np.asarray(canvas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", required=True, type=Path, help="Photo of the physical assembly")
    parser.add_argument("--cad", required=True, type=Path, help="CAD render corresponding to the mask")
    parser.add_argument("--mask", required=True, type=Path, help="RGB mask with stencil values in the red channel")
    parser.add_argument("--parts", required=True, type=Path, help="Part-name-to-pixel-map JSON")
    parser.add_argument("--out", type=Path, default=Path("output"), help="Output directory")
    parser.add_argument("--min-area", type=int, default=500, help="Smaller CAD masks are reported uncertain")
    parser.add_argument("--present-threshold", type=float, default=0.40)
    parser.add_argument("--absent-threshold", type=float, default=0.12)
    parser.add_argument("--edge-tolerance", type=float, default=8.0,
                        help="Maximum photo-edge distance in full-resolution pixels")
    args = parser.parse_args()

    real = read_rgb(args.real)
    cad = read_rgb(args.cad)
    labels = read_labels(args.mask)
    parts = load_parts(args.parts, args.mask)
    if labels.shape != cad.shape[:2]:
        raise ValueError(f"Mask {labels.shape[::-1]} and CAD image {cad.shape[1::-1]} sizes differ")
    args.out.mkdir(parents=True, exist_ok=True)

    try:
        h, registration = register(cad, real, labels)
        results, warped_labels = score_parts(
            cad, labels, parts, h, real, args.min_area,
            args.present_threshold, args.absent_threshold, args.edge_tolerance,
        )
        registration["status"] = "ok"
    except RuntimeError as exc:
        # Avoid confident guesses when the photo and render cannot be aligned.
        results = [PartResult(name, value, "uncertain", 0.0, 0.0, 0.0, int((labels == value).sum())) for name, value in parts]
        warped_labels = np.zeros(real.shape[:2], dtype=labels.dtype)
        h = np.eye(3)
        registration = {"status": "failed", "reason": str(exc)}

    # The CAD view shows the expected parts; the photo view shows projected
    # labels in the same colors and makes missing/uncertain parts obvious.
    cad_overlay = paint_overlay(cad, labels, results)
    real_overlay = paint_overlay(real, warped_labels, results)
    Image.fromarray(cad_overlay).save(args.out / "cad_parts.png")
    Image.fromarray(real_overlay).save(args.out / "real_parts.png")
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in results)
    summary = {
        "registration": registration,
        "counts": {status: sum(r.status == status for r in results) for status in ("present", "absent", "uncertain")},
        "parts": [asdict(row) for row in results],
        "thresholds": {"present": args.present_threshold, "absent": args.absent_threshold,
                       "edge_tolerance_px": args.edge_tolerance},
        "interpretation": "boundary_support and template_support are edge-match fractions, not probabilities. combined_support is their mean. Statuses are heuristic and must be checked against labeled images.",
        "note": "Baseline edge-support heuristic. Validate thresholds and alignment against labeled real photos before operational use.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"registration": registration, "counts": summary["counts"], "outputs": str(args.out.resolve())}, indent=2))


if __name__ == "__main__":
    main()
