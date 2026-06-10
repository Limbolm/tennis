"""视频导入与抽帧"""
import cv2


def load_video(path, target_fps=15):
    """加载视频并按目标 FPS 抽帧。

    Returns:
        frames: list of (frame_id, ndarray)
        src_fps: 原始帧率
    """
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(round(src_fps / target_fps)))

    frames = []
    frame_id = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_id % frame_interval == 0:
            frames.append((frame_id, frame))
        frame_id += 1
    cap.release()
    return frames, src_fps


def get_video_info(path):
    """获取视频基础信息。"""
    cap = cv2.VideoCapture(path)
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return info
