"""YOLOv8n 球检测封装。"""
from ultralytics import YOLO


class BallDetector:
    """使用 YOLOv8 预训练权重检测网球。COCO sports ball 类别 = 32。"""

    BALL_CLASS_ID = 32

    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.25):
        # 首次运行自动下载权重
        self.model = YOLO(model_path)
        self.conf = conf

    def detect_frame(self, frame):
        results = self.model(frame, conf=self.conf, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                if int(box.cls) == self.BALL_CLASS_ID:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    detections.append(
                        {
                            "bbox": (float(x1), float(y1), float(x2), float(y2)),
                            "center": (float(cx), float(cy)),
                            "conf": float(box.conf),
                        }
                    )
        return detections

    def detect_video(self, frames):
        """对一组 (frame_id, frame) 元组批量检测。"""
        all_detections = []
        for frame_id, frame in frames:
            all_detections.append((frame_id, self.detect_frame(frame)))
        return all_detections
