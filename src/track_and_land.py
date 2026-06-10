"""球追踪 + 落点检测。

落点检测: y 方向速度由负转正 + 高度局部极大值 = 球到最低点。
加入"反弹过滤": 同一回合内,第二个落点高度必须 > 0.5 * 第一个,否则视为同一次弹跳。
"""
import numpy as np
from filterpy.kalman import KalmanFilter


class BallTracker:
    """单球追踪: 取每帧置信度最高的检测, 卡尔曼平滑。"""

    def __init__(self, max_distance: float = 120.0):
        self.history = []
        self.kf = None
        self.max_distance = max_distance

    def _init_kf(self, x, y):
        kf = KalmanFilter(dim_x=4, dim_z=2)
        kf.F = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=float,
        )
        kf.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
        kf.x = np.array([x, y, 0, 0], dtype=float).reshape(4, 1)
        kf.P *= 1000
        kf.R *= 5
        return kf

    def update(self, frame_id, detections):
        if not detections:
            return False

        best = max(detections, key=lambda d: d["conf"])
        cx, cy = best["center"]

        if not self.history:
            self.kf = self._init_kf(cx, cy)
            self.history.append((frame_id, cx, cy))
            return True

        last_x, last_y = self.history[-1][1], self.history[-1][2]
        dist = np.hypot(cx - last_x, cy - last_y)
        if dist > self.max_distance:
            self.kf = self._init_kf(cx, cy)
            self.history = [(frame_id, cx, cy)]
            return True

        self.kf.predict()
        self.kf.update([cx, cy])
        sx, sy = self.kf.x[0, 0], self.kf.x[1, 0]
        self.history.append((frame_id, sx, sy))
        return True

    def get_trajectory(self):
        return list(self.history)


class LandingDetector:
    """检测球的落地瞬间 + 过滤同一次弹跳的二次触地。"""

    def __init__(self, window: int = 4, min_rebound_ratio: float = 0.5):
        self.window = window
        self.min_rebound_ratio = min_rebound_ratio

    def find_landings(self, trajectory):
        if len(trajectory) < self.window * 2 + 1:
            return []

        positions = np.array([(t[1], t[2]) for t in trajectory])
        frame_ids = [t[0] for t in trajectory]
        candidates = []

        for i in range(self.window, len(positions) - self.window):
            local = positions[i - self.window: i + self.window + 1, 1]
            if positions[i, 1] < local.max():
                continue
            v_before = positions[i, 1] - positions[i - 2, 1]
            v_after = positions[i + 2, 1] - positions[i, 1]
            if v_before < 0 < v_after:
                candidates.append({
                    "frame_id": frame_ids[i],
                    "position": (float(positions[i, 0]), float(positions[i, 1])),
                    "y_pixel": float(positions[i, 1]),
                    "index": i,
                })

        # 过滤: 同回合内,前一个落点之上 (y 更小) 一定比例内的二次触地视为弹跳
        filtered = []
        for cand in candidates:
            if filtered:
                last = filtered[-1]
                # 距离上一落点 < 30 帧 + 高度差 < (起点到上一落点距离 * ratio) = 弹跳
                if cand["frame_id"] - last["frame_id"] < 30:
                    rise = last["y_pixel"] - last.get("prev_y", last["y_pixel"])
                    fall = cand["y_pixel"] - last["y_pixel"]
                    if rise > 0 and fall / rise < (1 - self.min_rebound_ratio):
                        # 是弹跳,跳过
                        continue
            filtered.append(cand)
        return filtered
