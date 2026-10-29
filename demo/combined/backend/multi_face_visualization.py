"""Faithful OpenCV multi-face renderer migrated for P3-M2.

The public drawing functions modify a uint8 BGR image in place and return
``None``, matching the original combined demo.  Use
``result_mapping.render_frame_result`` when the source frame must be retained.
"""

import cv2
import numpy as np


# One primary BGR color per visible face.  It is shared by its box, badge and
# expression pill and deliberately cycles after eight faces.
_FACE_COLORS_BGR = [
    (60, 180, 255),
    (180, 230, 80),
    (255, 120, 100),
    (200, 100, 255),
    (50, 220, 250),
    (255, 180, 60),
    (100, 255, 180),
    (130, 70, 255),
]


def _face_color_bgr(index: int) -> tuple:
    return _FACE_COLORS_BGR[index % len(_FACE_COLORS_BGR)]


def _darker_bgr(bgr: tuple, factor: float = 0.55) -> tuple:
    return tuple(max(0, int(channel * factor)) for channel in bgr)


def _get_text_vertical_extent(text, font, scale, thickness):
    return cv2.getTextSize(text, font, scale, thickness)[0] + (cv2.getTextSize(text, font, scale, thickness)[1],)


def _pick_font_scale_for_width(text, font, thickness, max_width, preferred_scale, min_scale=0.35):
    scale = float(preferred_scale)
    tw, th, bl = _get_text_vertical_extent(text, font, scale, thickness)
    while scale > min_scale and tw > max_width:
        scale *= 0.88
        tw, th, bl = _get_text_vertical_extent(text, font, scale, thickness)
    if tw > max_width:
        scale = min_scale
        tw, th, bl = _get_text_vertical_extent(text, font, scale, thickness)
    return scale, tw, th, bl


def _rect_intersects(a, b, pad_a=0, pad_b=0) -> bool:
    ax1, ay1, ax2, ay2 = a[0] - pad_a, a[1] - pad_a, a[2] + pad_a, a[3] + pad_a
    bx1, by1, bx2, by2 = b[0] - pad_b, b[1] - pad_b, b[2] + pad_b, b[3] + pad_b
    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)


def _rect_clip_to_image(rect, width: int, height: int, margin: int) -> tuple | None:
    x1, y1, x2, y2 = rect
    x1 = max(margin, min(x1, width - margin))
    y1 = max(margin, min(y1, height - margin))
    x2 = max(margin, min(x2, width - margin))
    y2 = max(margin, min(y2, height - margin))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _blend_rect_bgr(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, bgr: tuple, alpha: float) -> None:
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2].astype(np.float32)
    color = np.array(bgr, dtype=np.float32).reshape(1, 1, 3)
    img[y1:y2, x1:x2] = (roi * (1.0 - alpha) + color * alpha).astype(np.uint8)


def _put_text_shadow(img, text, org, font, scale, color, thickness, shadow_delta=(1, 1)):
    ox, oy = int(org[0]), int(org[1])
    cv2.putText(img, text, (ox + shadow_delta[0], oy + shadow_delta[1]), font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, (ox, oy), font, scale, color, thickness, cv2.LINE_AA)


def _score_label_layout(img, text, x1, y1, x2, y2, font, preferred_scale, thickness, margin):
    height, width = img.shape[:2]
    scale = float(preferred_scale)
    tw, th, bl = _get_text_vertical_extent(text, font, scale, thickness)
    max_width = max(1, width - 2 * margin)
    while scale > 0.3 and tw > max_width:
        scale *= 0.9
        tw, th, bl = _get_text_vertical_extent(text, font, scale, thickness)
    org_x = max(margin, min(int(x1), width - margin - tw))
    org_y = y1 + 12
    if org_y + bl > height - margin:
        org_y = height - margin - bl
    if org_y - th < margin:
        org_y = min(y2 + 12 + th, height - margin - bl)
    if org_y - th < margin:
        org_y = margin + th
    if org_x + tw > width - margin:
        org_x = max(margin, width - margin - tw)
    return {"org": (org_x, org_y), "scale": scale, "rect": (org_x, org_y - th, org_x + tw, org_y + bl)}


def _put_score_label(img, text, x1, y1, x2, y2, font, preferred_scale, thickness, color, margin):
    layout = _score_label_layout(img, text, x1, y1, x2, y2, font, preferred_scale, thickness, margin)
    cv2.putText(img, text, layout["org"], font, layout["scale"], color, thickness, cv2.LINE_AA)
    return layout["rect"]


def _measure_expression_pill(line1, line2, font, scale1, scale2, thickness, pad_x, pad_y, line_gap):
    tw1, th1, bl1 = _get_text_vertical_extent(line1, font, scale1, thickness)
    tw2, th2, bl2 = _get_text_vertical_extent(line2, font, scale2, thickness)
    inner_width = max(tw1, tw2)
    inner_height = th1 + bl1 + line_gap + th2 + bl2
    return inner_width + 2 * pad_x, inner_height + 2 * pad_y, tw1, th1, bl1, tw2, th2, bl2


def _draw_expression_pill_with_leader(img_raw, line1, line2, x1, y1, x2, y2, pill_rect, anchor_face_xy, anchor_pill_xy, color_bgr, font, scale1, scale2, thickness, pad_x, pad_y, line_gap):
    px1, py1, px2, py2 = pill_rect
    height, width = img_raw.shape[:2]
    clipped = _rect_clip_to_image((px1, py1, px2, py2), width, height, 0)
    if clipped is None:
        return
    px1, py1, px2, py2 = clipped
    _blend_rect_bgr(img_raw, px1, py1, px2, py2, _darker_bgr(color_bgr, 0.45), 0.82)
    cv2.rectangle(img_raw, (px1, py1), (px2, py2), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(img_raw, (px1, py1), (px2, py2), color_bgr, 2, cv2.LINE_AA)
    _, th1, bl1 = _get_text_vertical_extent(line1, font, scale1, thickness)
    _, th2, bl2 = _get_text_vertical_extent(line2, font, scale2, thickness)
    tx = px1 + pad_x
    ty1 = py1 + pad_y + th1
    ty2 = ty1 + bl1 + line_gap + th2
    _put_text_shadow(img_raw, line1, (tx, ty1), font, scale1, (255, 255, 255), thickness)
    _put_text_shadow(img_raw, line2, (tx, ty2), font, scale2, (240, 248, 255), thickness)
    afx, afy = anchor_face_xy
    apx, apy = anchor_pill_xy
    cv2.line(img_raw, (int(afx), int(afy)), (int(apx), int(apy)), color_bgr, 2, cv2.LINE_AA)
    cv2.circle(img_raw, (int(afx), int(afy)), 4, color_bgr, -1, cv2.LINE_AA)
    cv2.circle(img_raw, (int(afx), int(afy)), 4, (255, 255, 255), 1, cv2.LINE_AA)


def _plan_expression_pill(img_raw, line1, line2, x1, y1, x2, y2, color_bgr, all_face_boxes, occupied_label_rects, score_label_rects, font, margin, gap):
    height, width = img_raw.shape[:2]
    max_text_width = max(80, width - 2 * margin)
    scale1, _, _, _ = _pick_font_scale_for_width(line1, font, 1, max_text_width, 0.62, min_scale=0.34)
    scale2, _, _, _ = _pick_font_scale_for_width(line2, font, 1, max_text_width, 0.52, min_scale=0.30)
    thickness, pad_x, pad_y, line_gap = 1, 8, 6, 3
    pill_width, pill_height, *_ = _measure_expression_pill(line1, line2, font, scale1, scale2, thickness, pad_x, pad_y, line_gap)
    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
    obstacles = [(fx1 - 3, fy1 - 3, fx2 + 3, fy2 + 3) for fx1, fy1, fx2, fy2 in all_face_boxes if (fx1, fy1, fx2, fy2) != (x1, y1, x2, y2)]

    def cost_for(pill_x1, pill_y1, priority):
        rect = pill_x1, pill_y1, pill_x1 + pill_width, pill_y1 + pill_height
        if rect[0] < margin or rect[1] < margin or rect[2] > width - margin or rect[3] > height - margin:
            return 10**9, priority, 0
        face_overlaps = sum(_rect_intersects(rect, obstacle) for obstacle in obstacles)
        label_overlaps = sum(_rect_intersects(rect, label, pad_a=2, pad_b=2) for label in occupied_label_rects)
        score_overlaps = sum(_rect_intersects(rect, score_rect, pad_a=3, pad_b=3) for score_rect in score_label_rects)
        if _rect_intersects(rect, (x1, y1, x2, y2), pad_a=2, pad_b=0):
            face_overlaps += 2
        # Score text and complete expression pills must remain readable.  Face
        # overlap stays preferable to covering either text layer when the
        # image is geometrically crowded.
        return face_overlaps * 5000 + label_overlaps * 10000 + score_overlaps * 20000 + priority, priority, 0

    candidates = [
        (center_x - pill_width // 2, y1 - gap - pill_height, 0, (center_x, y1), (center_x, y1 - gap - pill_height + pill_height)),
        (center_x - pill_width // 2, y2 + gap, 1, (center_x, y2), (center_x, y2 + gap)),
        (x1 - gap - pill_width, center_y - pill_height // 2, 2, (x1, center_y), (x1 - gap - pill_width + pill_width, center_y)),
        (x2 + gap, center_y - pill_height // 2, 3, (x2, center_y), (x2 + gap, center_y)),
        (x1 - gap - pill_width, y1 - gap - pill_height, 4, (x1, y1), (x1 - gap, y1 - gap)),
        (x2 + gap, y1 - gap - pill_height, 5, (x2, y1), (x2 + gap, y1 - gap)),
        # Offset top/bottom alternatives preserve the original overall
        # placement strategy while giving dense grids a way around score text.
        (center_x - pill_width // 2 - pill_width // 3, y1 - gap - pill_height, 6, (center_x, y1), (center_x, y1 - gap)),
        (center_x - pill_width // 2 + pill_width // 3, y1 - gap - pill_height, 7, (center_x, y1), (center_x, y1 - gap)),
        (center_x - pill_width // 2 - pill_width // 3, y2 + gap, 8, (center_x, y2), (center_x, y2 + gap)),
        (center_x - pill_width // 2 + pill_width // 3, y2 + gap, 9, (center_x, y2), (center_x, y2 + gap)),
    ]
    best = None
    for px, py, priority, anchor_face, anchor_pill in candidates:
        px = max(margin, min(px, width - margin - pill_width))
        py = max(margin, min(py, height - margin - pill_height))
        candidate = cost_for(px, py, priority), px, py, anchor_face, anchor_pill
        if best is None or candidate[0] < best[0]:
            best = candidate
    _, px, py, anchor_face, anchor_pill = best
    pill_rect = px, py, px + pill_width, py + pill_height
    occupied_label_rects.append(pill_rect)
    return {"pill_rect": pill_rect, "anchor_face": anchor_face, "anchor_pill": anchor_pill, "scale1": scale1, "scale2": scale2, "pad_x": pad_x, "pad_y": pad_y, "line_gap": line_gap, "font": font, "thickness": thickness, "color_bgr": color_bgr}


def _draw_face_index_badge(img_raw, x1, y1, x2, y2, display_num: int, color_bgr: tuple):
    radius = max(10, min(16, (x2 - x1) // 6))
    center_x, center_y = x2 - radius - 3, y1 + radius + 3
    cv2.circle(img_raw, (center_x, center_y), radius, color_bgr, -1, cv2.LINE_AA)
    cv2.circle(img_raw, (center_x, center_y), radius, (255, 255, 255), 1, cv2.LINE_AA)
    text = str(display_num)
    scale = 0.5 if display_num < 10 else 0.42
    tw, th, bl = _get_text_vertical_extent(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    _put_text_shadow(img_raw, text, (center_x - tw // 2, center_y + (th + bl) // 2 - bl // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, shadow_delta=(1, 1))


def _draw_detection_primitives(img_raw: np.ndarray, detection, display_idx: int, color_bgr: tuple):
    text = "{:.4f}".format(detection[4])
    b = list(map(int, detection))
    x1, y1, x2, y2 = b[:4]
    cv2.rectangle(img_raw, (x1, y1), (x2, y2), color_bgr, 2, cv2.LINE_AA)
    _put_score_label(img_raw, text, x1, y1, x2, y2, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1, (255, 255, 255), margin=4)
    _draw_face_index_badge(img_raw, x1, y1, x2, y2, display_idx, color_bgr)
    cv2.circle(img_raw, (b[5], b[6]), 1, (0, 0, 255), 4)
    cv2.circle(img_raw, (b[7], b[8]), 1, (0, 255, 255), 4)
    cv2.circle(img_raw, (b[9], b[10]), 1, (255, 0, 255), 4)
    cv2.circle(img_raw, (b[11], b[12]), 1, (0, 255, 0), 4)
    cv2.circle(img_raw, (b[13], b[14]), 1, (255, 0, 0), 4)


def _draw_expression_plan(img_raw, line1, line2, x1, y1, x2, y2, plan):
    _draw_expression_pill_with_leader(img_raw, line1, line2, x1, y1, x2, y2, plan["pill_rect"], plan["anchor_face"], plan["anchor_pill"], plan["color_bgr"], plan["font"], plan["scale1"], plan["scale2"], plan["thickness"], plan["pad_x"], plan["pad_y"], plan["line_gap"])


def draw_all_faces_with_layout(img_raw, face_pairs):
    """Draw visible ``(detection_row, expression_result | None)`` pairs in place."""
    if not face_pairs:
        return
    int_boxes = [tuple(list(map(int, detection))[:4]) for detection, _ in face_pairs]
    placement_order = sorted(range(len(face_pairs)), key=lambda index: (int_boxes[index][1], int_boxes[index][0]))
    score_label_rects = []
    for detection, _ in face_pairs:
        b = list(map(int, detection))
        score_label_rects.append(_score_label_layout(img_raw, "{:.4f}".format(detection[4]), b[0], b[1], b[2], b[3], cv2.FONT_HERSHEY_DUPLEX, 0.5, 1, margin=4)["rect"])

    # Plan all expression pills before any are drawn.  The plans account for
    # every detection score, including those drawn later in placement order.
    occupied_label_rects = []
    expression_plans = {}
    for pair_index in placement_order:
        detection, expression_result = face_pairs[pair_index]
        if expression_result is None or (expression_result["top_class"] == "Unknown" and expression_result["confidence"] <= 0.0):
            continue
        b = list(map(int, detection))
        line1 = f"#{pair_index + 1}  {expression_result['top_class']}"
        line2 = f"confidence {expression_result['confidence'] * 100.0:.1f}%"
        expression_plans[pair_index] = (line1, line2, _plan_expression_pill(img_raw, line1, line2, b[0], b[1], b[2], b[3], _face_color_bgr(pair_index), int_boxes, occupied_label_rects, score_label_rects, cv2.FONT_HERSHEY_DUPLEX, margin=6, gap=8))

    for pair_index in placement_order:
        detection, _ = face_pairs[pair_index]
        _draw_detection_primitives(img_raw, detection, pair_index + 1, _face_color_bgr(pair_index))
    for pair_index in placement_order:
        if pair_index not in expression_plans:
            continue
        detection, _ = face_pairs[pair_index]
        b = list(map(int, detection))
        line1, line2, plan = expression_plans[pair_index]
        _draw_expression_plan(img_raw, line1, line2, b[0], b[1], b[2], b[3], plan)


def draw_detection_and_expression(img_raw, detection, expression_result=None):
    """Original single-face compatibility wrapper."""
    draw_all_faces_with_layout(img_raw, [(detection, expression_result)])


def draw_expression_only(img_raw, detection, expression_result):
    """Original compatibility helper; new multi-face code uses the main entry point."""
    if expression_result is None or (expression_result["top_class"] == "Unknown" and expression_result["confidence"] <= 0.0):
        return
    b = list(map(int, detection))
    x1, y1, x2, y2 = b[:4]
    color_bgr = _face_color_bgr(0)
    line1 = f"#1  {expression_result['top_class']}"
    line2 = f"confidence {expression_result['confidence'] * 100:.1f}%"
    plan = _plan_expression_pill(img_raw, line1, line2, x1, y1, x2, y2, color_bgr, [(x1, y1, x2, y2)], [], [], cv2.FONT_HERSHEY_DUPLEX, margin=6, gap=8)
    _draw_expression_pill_with_leader(img_raw, line1, line2, x1, y1, x2, y2, plan["pill_rect"], plan["anchor_face"], plan["anchor_pill"], plan["color_bgr"], plan["font"], plan["scale1"], plan["scale2"], plan["thickness"], plan["pad_x"], plan["pad_y"], plan["line_gap"])
