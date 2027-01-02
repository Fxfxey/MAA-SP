# SilverRoutine, MIT, Copyright (c) 2026 SVHP contributors. See THIRD_PARTY_LICENSES.md.
# Adapted 2026-12-31 from stamina.py: ordinary training, bright reward branch only.
"""Visual evidence for walking to a training reward after a confirmed victory."""

import cv2
import numpy as np

ROI_REWARD_GLOW = (0.02, 0.18, 0.98, 0.66)


def find_reward_glow(image: np.ndarray) -> tuple[int, int, int, int] | None:
    """Find the bright reward core and its surrounding violet halo."""
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    x0 = max(0, int(round(ROI_REWARD_GLOW[0] * w)))
    y0 = max(0, int(round(ROI_REWARD_GLOW[1] * h)))
    x1 = min(w, int(round(ROI_REWARD_GLOW[2] * w)))
    y1 = min(h, int(round(ROI_REWARD_GLOW[3] * h)))
    if x1 <= x0 or y1 <= y0:
        return None

    roi = image[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    core = ((val >= 238) & (sat <= 75)).astype(np.uint8)
    halo = ((hue >= 100) & (hue <= 155) & (sat >= 22) & (val >= 115)).astype(np.uint8)
    purple_halo = ((hue >= 116) & (hue <= 155) & (sat >= 22) & (val >= 115)).astype(np.uint8)

    num, _, stats, centroids = cv2.connectedComponentsWithStats(core, connectivity=8)
    best: tuple[float, int, int, int, int] | None = None
    rh, rw = roi.shape[:2]
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 120 or area > 45000:
            continue
        bx, by = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        bw, bh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        ratio = bw / max(1, bh)
        if not (0.8 <= ratio <= 5.0):
            continue
        ya, yb = max(0, by - 20), min(rh, by + bh + 20)
        xa, xb = max(0, bx - 25), min(rw, bx + bw + 25)
        halo_score = float(halo[ya:yb, xa:xb].mean())
        purple_score = float(purple_halo[ya:yb, xa:xb].mean())
        if halo_score < 0.22 or purple_score < 0.22:
            continue
        # 拒绝明亮天空大背景中的白云（真光团是局部发光体，外围大框不会整片高亮）
        ya2, yb2 = max(0, by - 60), min(rh, by + bh + 60)
        xa2, xb2 = max(0, bx - 70), min(rw, bx + bw + 70)
        outer_bright = float((val[ya2:yb2, xa2:xb2] >= 180).mean())
        if outer_bright >= 0.72:
            continue
        cx = x0 + int(round(float(centroids[i][0])))
        cy = y0 + int(round(float(centroids[i][1])))
        # 映射回 1920×1080 参考坐标口径的面积
        scale = (1920.0 * 1080.0) / max(1.0, float(w * h))
        ref_area = int(round(area * scale))
        est_dist = 4 if ref_area >= 12000 else (9 if ref_area >= 3000 else 16)
        score = purple_score * 80.0 + halo_score * 30.0 + min(ref_area, 8000) / 40.0
        if best is None or score > best[0]:
            best = (score, est_dist, cx, cy, ref_area)

    if best is not None:
        _, est_dist, cx, cy, ref_area = best
        return est_dist, cx, cy, ref_area

    return None


def read_levels(image):
    """cap_092: exactly one highlight, contiguous unlocked rows, distinct lock badges."""
    selected = None
    highest = 0
    for level in range(1, 7):
        y = 96 + 54 * (level - 1)
        row = image[y - 11 : y + 11]
        badge = row[:, 209:230].mean(axis=2)
        ink = np.percentile(row[:, 65:155].mean(axis=2), 95)
        if row[:, 175:200].mean() > 150:
            if selected is not None or badge.min() < 150:
                return None
            selected = level
        elif ink < 60 and np.percentile(badge, 95) > 55:
            continue
        elif ink < 70 or np.percentile(badge, 95) > 40:
            return None
        if level != highest + 1:
            return None
        highest = level
    return (selected, highest) if selected else None


def single_selected(image):
    """cap_085: require a gold x1 radio and the dark, empty x2 row."""
    one = image[307:330, 865:888]
    two = image[397:420, 865:888]
    gold = (one[:, :, 2] > 180) & (one[:, :, 1] > 160) & (one[:, :, 0] < 170)
    return bool(
        gold.sum() > 60
        and two.mean() < 45
        and image[397:420, 790:830].mean() < 40
        and image[307:330, 790:830, 0].mean() > 85
    )
