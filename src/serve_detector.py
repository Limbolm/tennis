"""发球自动检测。

通过球轨迹的形态特征识别"抛球 + 击球"动作。
业余视频中识别的核心特征:
  1. 球从低处开始 (球员手中)
  2. 垂直上升到最高点 (抛球)
  3. 静止 1-3 帧 (最高点)
  4. 突然下坠,速度方向反转 (击球)
  5. 球往对面半场飞
"""
import numpy as np


def detect_serves(trajectory, H=None, court=None, min_height_run=20):
    """从轨迹里检测发球回合。

    Parameters
    ----------
    trajectory : list of (frame_id, x, y)  像素坐标
    H : 单应性矩阵 (可选,用于像素->米,提高稳定性)
    court : CourtModel (可选)
    min_height_run : 上升段最小像素位移,过滤抖动

    Returns
    -------
    list of dict: {type: "serve", hit_frame, toss_apex, toss_release, ...}
    """
    if len(trajectory) < 12:
        return []

    # 像素 -> 米
    if H is not None and court is not None:
        positions_m = []
        for _, px, py in trajectory:
            pt = np.array([[[px, py]]], dtype=np.float32)
            bev = cv2_perspective_transform(pt, H)[0, 0]
            positions_m.append(bev)
        positions_m = np.array(positions_m)
    else:
        # 退化方案: 直接用像素 y,符号相反
        positions_m = np.array([(t[1], -t[2]) for t in trajectory])

    frame_ids = [t[0] for t in trajectory]
    ys = positions_m[:, 1]
    serves = []

    # 扫描: 找 y 局部极大值附近的"抛物线+下坠"模式
    win = 4
    for i in range(win, len(ys) - win):
        local = ys[i - win: i + win + 1]
        if ys[i] < local.max():
            continue
        if ys[i] <= ys[i - 1] or ys[i] <= ys[i + 1]:
            continue

        # 找上升段起点 (连续单调递增的最早点)
        rise_start = i
        while rise_start > 0 and ys[rise_start] > ys[rise_start - 1]:
            rise_start -= 1

        # 找下降段终点 (连续单调递减的最后一个点)
        fall_end = i
        while fall_end < len(ys) - 1 and ys[fall_end] > ys[fall_end + 1]:
            fall_end += 1

        rise_height = ys[i] - ys[rise_start]
        fall_height = ys[i] - ys[fall_end]

        # 发球条件:
        # - 上升段有明显高度
        # - 落点 (y 最大) 后有明显下坠
        # - 整个过程 > 0.3s (在 30fps 下约 9 帧)
        if rise_height < min_height_run or fall_height < min_height_run:
            continue
        span = fall_end - rise_start
        if span < 8 or span > 90:
            continue

        serves.append({
            "type": "serve",
            "toss_release_frame": frame_ids[rise_start],
            "toss_apex_frame": frame_ids[i],
            "hit_frame": frame_ids[fall_end],  # 击球瞬间近似
            "apex_y_m": float(ys[i]),
            "release_y_m": float(ys[rise_start]),
            "rise_height_px": float(rise_height),
            "duration_frames": int(span),
        })

    # 去重: 同一个抛球可能被识别为多个 apex,保留最高的一个
    deduped = _dedup_serves(serves, min_gap=20)
    return deduped


def cv2_perspective_transform(pt, H):
    import cv2
    return cv2.perspectiveTransform(pt, H)


def _dedup_serves(serves, min_gap):
    if not serves:
        return []
    serves = sorted(serves, key=lambda s: -s["apex_y_m"])
    kept = []
    for s in serves:
        too_close = any(
            abs(s["toss_apex_frame"] - k["toss_apex_frame"]) < min_gap
            for k in kept
        )
        if not too_close:
            kept.append(s)
    return sorted(kept, key=lambda s: s["toss_apex_frame"])
