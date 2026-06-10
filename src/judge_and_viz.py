"""出界判定 + 可视化。"""
import cv2
import numpy as np

from src.court_model import CourtModel

# 鸟瞰图绘制尺寸
BEV_W, BEV_H = 400, 400
BEV_SCALE_X = BEV_W / 23.77
BEV_SCALE_Y_BASE = BEV_H / 16.46  # 整场 16.46m


def pixel_to_bev(point_xy, H):
    """像素坐标 -> 鸟瞰图坐标 (米)。"""
    pt = np.array([[[point_xy[0], point_xy[1]]]], dtype=np.float32)
    return cv2.perspectiveTransform(pt, H)[0, 0]


def judge_landing(landing_bev, court, is_serve=False, server_side="near", server_at="right"):
    """根据场地模型判定出界。"""
    bev = (float(landing_bev[0]), float(landing_bev[1]))
    if is_serve:
        return court.judge_serve(bev, server_side=server_side, server_at=server_at)
    return court.judge_rally(bev)


class Visualizer:
    """在视频帧上叠加: 标定点、轨迹鸟瞰图、落点、判定结果。"""

    def __init__(self, H, court_points, court: CourtModel):
        self.H = H
        self.court_points = court_points
        self.court = court

    def draw(self, frame, trajectory_bev=None, current_landing_bev=None,
             judgment=None, ball_center_px=None, serve_indicator=None):
        vis = frame.copy()

        # 标定角点
        for i, pt in enumerate(self.court_points):
            x, y = int(pt[0]), int(pt[1])
            cv2.circle(vis, (x, y), 10, (0, 255, 255), -1)
            cv2.putText(
                vis, str(i + 1), (x + 12, y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
            )

        # 当前帧球位置
        if ball_center_px is not None:
            x, y = int(ball_center_px[0]), int(ball_center_px[1])
            cv2.circle(vis, (x, y), 6, (0, 200, 255), -1)
            cv2.circle(vis, (x, y), 12, (0, 200, 255), 2)

        # 右下角鸟瞰图
        ox = vis.shape[1] - BEV_W - 20
        oy = vis.shape[0] - BEV_H - 20
        self._draw_bev(vis, ox, oy, trajectory_bev, current_landing_bev, judgment, serve_indicator)
        return vis

    def _draw_bev(self, frame, ox, oy, trajectory, landing, judgment, serve_indicator):
        # 球场底色
        cv2.rectangle(
            frame, (ox, oy), (ox + BEV_W, oy + BEV_H), (40, 40, 40), -1,
        )

        # 缩放 (整场按 16.46m 算,半场按 8.23m 算)
        sx = BEV_SCALE_X
        sy = BEV_H / self.court.total_height

        # 外边线
        for name, seg in self.court.get_court_lines().items():
            x1, y1, x2, y2 = seg
            p1 = (int(x1 * sx) + ox, int(y1 * sy) + oy)
            p2 = (int(x2 * sx) + ox, int(y2 * sy) + oy)
            cv2.line(frame, p1, p2, (220, 220, 220), 2)

        # 中线、发球线、球网
        for name, seg in self.court.get_internal_lines().items():
            x1, y1, x2, y2 = seg
            p1 = (int(x1 * sx) + ox, int(y1 * sy) + oy)
            p2 = (int(x2 * sx) + ox, int(y2 * sy) + oy)
            if name == "net":
                cv2.line(frame, p1, p2, (255, 255, 255), 2)
            elif "serve" in name:
                cv2.line(frame, p1, p2, (180, 180, 180), 1)
            elif "singles" in name:
                cv2.line(frame, p1, p2, (200, 100, 100), 1)
            else:
                cv2.line(frame, p1, p2, (160, 160, 160), 1)

        # 轨迹
        if trajectory and len(trajectory) >= 2:
            for i in range(1, len(trajectory)):
                p1 = (
                    int(trajectory[i - 1][0] * sx) + ox,
                    int(trajectory[i - 1][1] * sy) + oy,
                )
                p2 = (
                    int(trajectory[i][0] * sx) + ox,
                    int(trajectory[i][1] * sy) + oy,
                )
                cv2.line(frame, p1, p2, (0, 255, 255), 2)

        # 发球指示 (抛球最高点)
        if serve_indicator is not None:
            tx, ty = serve_indicator
            px = int(tx * sx) + ox
            py = int(ty * sy) + oy
            cv2.circle(frame, (px, py), 6, (255, 0, 255), -1)

        # 落点 + 判定
        if landing is not None:
            px = int(landing[0] * sx) + ox
            py = int(landing[1] * sy) + oy
            color = (0, 255, 0) if (judgment and judgment.get("is_in")) else (0, 0, 255)
            cv2.circle(frame, (px, py), 8, color, -1)
            label = "IN" if (judgment and judgment.get("is_in")) else "OUT"
            cv2.putText(
                frame, label, (px + 12, py),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
            )
            if judgment:
                cv2.putText(
                    frame,
                    f"{judgment.get('reason', '')}",
                    (ox, oy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                )
