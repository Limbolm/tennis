"""网球场几何模型 + 判定逻辑。

坐标系: 整场 23.77m x 16.46m
- x: 0 (左)  ~ 23.77 (右)
- y: 0 (我方底线)  ~ 8.23 (球网)  ~ 16.46 (对方底线)
- 中线 x = 11.885
- 发球线: y = 1.83 (我方), y = 14.63 (对方)
"""
import numpy as np


COURT_LENGTH = 23.77
SINGLES_WIDTH = 8.23
DOUBLES_WIDTH = 10.97
SERVE_LINE_DIST = 6.40
SINGLES_ALLEY = 0.915


class CourtModel:
    """球场几何 + 落点判定。"""

    def __init__(self, mode: str = "singles", full_court: bool = True):
        assert mode in ("singles", "doubles")
        self.mode = mode
        self.full_court = full_court
        self.width = SINGLES_WIDTH if mode == "singles" else DOUBLES_WIDTH
        self.total_height = self.width * 2 if full_court else self.width

        self.y_baseline_near = 0.0
        self.y_net = self.width
        self.y_baseline_far = self.total_height
        self.y_serve_near = self.width - SERVE_LINE_DIST
        self.y_serve_far = self.width + SERVE_LINE_DIST
        self.x_center = COURT_LENGTH / 2.0

    # ---------- 几何查询 ----------

    def get_court_lines(self):
        L = COURT_LENGTH
        H = self.total_height
        return {
            "baseline_near":  (0.0, 0.0, L, 0.0),
            "baseline_far":   (0.0, H, L, H),
            "sideline_left":  (0.0, 0.0, 0.0, H),
            "sideline_right": (L, 0.0, L, H),
        }

    def get_internal_lines(self):
        L = COURT_LENGTH
        H = self.total_height
        lines = {
            "center_line":     (self.x_center, 0.0, self.x_center, H),
            "net":             (0.0, self.y_net, L, self.y_net),
            "serve_line_near": (0.0, self.y_serve_near, L, self.y_serve_near),
            "serve_line_far":  (0.0, self.y_serve_far, L, self.y_serve_far),
        }
        if self.mode == "doubles":
            lines["singles_sideline_left"] = (SINGLES_ALLEY, 0.0, SINGLES_ALLEY, H)
            lines["singles_sideline_right"] = (L - SINGLES_ALLEY, 0.0, L - SINGLES_ALLEY, H)
        return lines

    # ---------- 判定 ----------

    def judge_rally(self, point):
        """普通回合 (非发球) 的出界判定。"""
        x, y = point
        L = COURT_LENGTH
        H = self.total_height

        if y < 0 or y > H:
            return self._out("底线外", "baseline")
        if x < 0 or x > L:
            return self._out("边线外", "sideline")
        if self.mode == "doubles":
            if 0 <= x < SINGLES_ALLEY or L - SINGLES_ALLEY < x <= L:
                return self._out("单打线外 (alley)", "singles_alley")
        return self._in("界内")

    def judge_serve(self, point, server_side="near", server_at="right"):
        """发球判定。

        Parameters
        ----------
        point : (x, y) 米
        server_side : "near" 我方发球,球应落对方半场;"far" 对方发球
        server_at : "right" "left" 发球员站位
        """
        x, y = point
        L = COURT_LENGTH
        W = self.width

        if server_side == "near":
            target_y_min, target_y_max = W, 2 * W
            serve_top = W + SERVE_LINE_DIST
            base_label = "baseline_far"
            serve_label = "serve_line_far"
        else:
            target_y_min, target_y_max = 0, W
            serve_top = W - SERVE_LINE_DIST
            base_label = "baseline_near"
            serve_label = "serve_line_near"

        if y < target_y_min:
            return self._out("未过网", "net")
        if y > target_y_max:
            return self._out("底线外", base_label)
        if server_side == "near" and y < serve_top:
            return self._out("发球线外 (短球)", serve_label)
        if server_side == "far" and y > serve_top:
            return self._out("发球线外 (短球)", serve_label)

        if x < 0 or x > L:
            return self._out("边线外", "sideline")

        if self.mode == "doubles":
            if 0 <= x < SINGLES_ALLEY or L - SINGLES_ALLEY < x <= L:
                return self._out("单打线外 (发球 alley)", "singles_alley")

        # 落点区 (发球方视角): 球在 y 较大一侧时,左/右按 x 判断;
        # 当 server_side=far (对方发到我方), 我方视角看是镜像的。
        # 统一按"发球方"视角: 发球方看球场时, x < 中心 = 右区 (right)
        if server_side == "near":
            landed_box = "right" if x < self.x_center else "left"
        else:
            # 对方发球, 站在对方底线 (y=W 附近) 看过来, x 方向相反
            landed_box = "right" if x >= self.x_center else "left"

        if landed_box == server_at:
            return self._out(f"踩线失误 (落同侧 {landed_box})", "center_line")

        return self._in(f"发球 {landed_box} 区界内")

    # ---------- 内部 ----------

    def _in(self, reason):
        return {"is_in": True, "reason": reason, "line": None}

    def _out(self, reason, line):
        return {"is_in": False, "reason": reason, "line": line}
