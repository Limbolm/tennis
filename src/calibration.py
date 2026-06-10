"""手动标定。

支持 3 种模式:
  1. doubles: 4 个点 = 两条底线 + 两条双打边线 (边线外沿)
  2. singles: 4 个点 = 两条底线 + 两条单打边线 (边线内沿)
  3. mixed:   6 个点 = 4 条边线 + 2 条单打内边线 (精准双打)

点击顺序 (doubles/singles):
  P1: 我方底线左  (0, 0)
  P2: 我方底线右  (23.77, 0)
  P3: 对方底线右  (23.77, 16.46)
  P4: 对方底线左  (0, 16.46)
"""
import cv2
import numpy as np

COURT_LENGTH = 23.77
SINGLES_WIDTH = 8.23
DOUBLES_WIDTH = 10.97
SINGLES_ALLEY = 0.915


class Calibrator:
    """手动标定。"""

    def __init__(self, frame, mode: str = "doubles"):
        """
        mode : "singles" 或 "doubles"
            决定 4 个标定点对应的是单打边线还是双打边线
        """
        assert mode in ("singles", "doubles")
        self.mode = mode
        self.original = frame.copy()
        self.canvas = frame.copy()
        self.points = []
        self.n_points = 4
        self.point_names = [
            "BL (我方底线左)",
            "BR (我方底线右)",
            "FR (对方底线右)",
            "FL (对方底线左)",
        ]

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < self.n_points:
            self.points.append((x, y))
            cv2.circle(self.canvas, (x, y), 8, (0, 255, 0), -1)
            cv2.putText(
                self.canvas, str(len(self.points)), (x + 12, y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
            )
            cv2.imshow("Calibration", self.canvas)

    def _reset(self):
        self.points = []
        self.canvas = self.original.copy()
        cv2.imshow("Calibration", self.canvas)

    def run(self):
        cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Calibration", self._mouse_callback)

        guide = self.original.copy()
        msg = (
            f"[{self.mode.upper()}] Click 4 corners in order: "
            + " -> ".join(self.point_names)
            + ". Press r to reset, q to quit."
        )
        cv2.putText(
            guide, msg, (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
        )
        cv2.imshow("Calibration", guide)

        while len(self.points) < self.n_points:
            key = cv2.waitKey(1) & 0xFF
            if key == ord("r"):
                self._reset()
            elif key == ord("q"):
                cv2.destroyAllWindows()
                raise RuntimeError("Calibration cancelled by user")
        cv2.destroyAllWindows()
        return self.compute_homography()

    def compute_homography(self):
        width = SINGLES_WIDTH if self.mode == "singles" else DOUBLES_WIDTH
        H_total = width * 2  # 整场高度

        src = np.array(self.points, dtype=np.float32)
        dst = np.array(
            [
                [0.0, 0.0],
                [COURT_LENGTH, 0.0],
                [COURT_LENGTH, H_total],
                [0.0, H_total],
            ],
            dtype=np.float32,
        )
        H, _ = cv2.findHomography(src, dst)
        return H, self.points
