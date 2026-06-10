"""主流程: 加载 -> 标定 -> 检测 -> 追踪 -> 发球检测 -> 落点 -> 判定 -> 输出。"""
import argparse
import json
import os
from datetime import datetime

import cv2
import numpy as np

from src.ball_detect import BallDetector
from src.calibration import Calibrator
from src.court_model import CourtModel
from src.judge_and_viz import Visualizer, judge_landing, pixel_to_bev
from src.serve_detector import detect_serves
from src.track_and_land import BallTracker, LandingDetector
from src.video_loader import get_video_info, load_video


def process_video(video_path, output_path, target_fps=15, mode="singles",
                  server_side="near", server_at="right"):
    """处理一段网球视频。

    Parameters
    ----------
    mode : "singles" 或 "doubles",决定标的是哪条边线
    server_side : "near" 我方发球,"far" 对方发球
    server_at : "right" "left" 发球员站位
    """
    court = CourtModel(mode=mode, full_court=True)

    # 1. 加载
    frames, src_fps = load_video(video_path, target_fps=target_fps)
    print(f"[1/5] Loaded {len(frames)} frames @ {target_fps} FPS")

    # 2. 标定 (按 mode 选边线)
    calibrator = Calibrator(frames[0][1], mode=mode)
    H, court_points = calibrator.run()
    print(f"[2/5] Calibration done ({mode})")

    # 3. 球检测
    detector = BallDetector()
    detections = detector.detect_video(frames)
    total_hits = sum(len(d) for _, d in detections)
    print(f"[3/5] Ball detection done, {total_hits} raw hits")

    # 4. 追踪 + 落点
    tracker = BallTracker()
    for frame_id, dets in detections:
        tracker.update(frame_id, dets)
    trajectory = tracker.get_trajectory()
    print(f"[4/5] Trajectory length: {len(trajectory)}")

    # 4.5 发球检测
    serves = detect_serves(trajectory, H=H, court=court)
    print(f"      Detected {len(serves)} serve(s)")

    # 落点检测
    landing_detector = LandingDetector()
    landings = landing_detector.find_landings(trajectory)
    print(f"      Found {len(landings)} candidate landing(s)")

    # 轨迹 -> 鸟瞰坐标
    trajectory_bev = [pixel_to_bev((t[1], t[2]), H) for t in trajectory]

    # 5. 判定 (发球 vs 普通回合)
    serve_frame_set = {s["hit_frame"] for s in serves}
    judgments = []
    for landing in landings:
        bev = pixel_to_bev(landing["position"], H)
        # 判断这个落点是否在发球回合内 (发球击球后 1 秒内)
        is_serve = any(
            0 <= landing["frame_id"] - sf <= 30
            for sf in serve_frame_set
        )
        result = judge_landing(
            bev, court,
            is_serve=is_serve,
            server_side=server_side,
            server_at=server_at,
        )
        result["frame_id"] = landing["frame_id"]
        result["bev"] = tuple(float(v) for v in bev)
        result["is_serve"] = is_serve
        judgments.append(result)
        verdict = "IN " if result["is_in"] else "OUT"
        kind = "SRV" if is_serve else "PLY"
        print(
            f"      [{kind}] frame {result['frame_id']:>6}: {verdict} "
            f"{result.get('reason', '')}"
        )

    # 渲染输出视频
    info = get_video_info(video_path)
    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        output_path, fourcc, src_fps, (info["width"], info["height"]),
    )
    vis = Visualizer(H, court_points, court)

    landing_index = {j["frame_id"]: j for j in judgments}
    serve_apex_bev = []
    for s in serves:
        # 抛球最高点对应 trajectory 里的位置
        for i, t in enumerate(trajectory):
            if t[0] == s["toss_apex_frame"]:
                serve_apex_bev.append(trajectory_bev[i])
                break

    frame_idx = 0
    ball_at_frame = {trajectory[i][0]: trajectory[i] for i in range(len(trajectory))}
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        cur_traj = None
        if trajectory and frame_idx <= trajectory[-1][0]:
            cur_traj = [
                trajectory_bev[i]
                for i, t in enumerate(trajectory)
                if t[0] <= frame_idx
            ]

        cur_landing = None
        cur_judgment = None
        for fid, j in landing_index.items():
            if 0 <= frame_idx - fid < 15:
                cur_landing = j["bev"]
                cur_judgment = j
                break

        # 抛球最高点指示
        cur_serve_indicator = None
        for s in serves:
            if s["toss_apex_frame"] - 2 <= frame_idx <= s["toss_apex_frame"] + 2:
                for i, t in enumerate(trajectory):
                    if t[0] == s["toss_apex_frame"]:
                        cur_serve_indicator = tuple(trajectory_bev[i])
                        break

        ball_px = None
        if frame_idx in ball_at_frame:
            ball_px = (ball_at_frame[frame_idx][1], ball_at_frame[frame_idx][2])

        out = vis.draw(frame, cur_traj, cur_landing, cur_judgment, ball_px, cur_serve_indicator)
        writer.write(out)
        frame_idx += 1

    cap.release()
    writer.release()

    # 日志
    log_path = output_path.replace(".mp4", ".json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump({
            "input": video_path,
            "timestamp": datetime.now().isoformat(),
            "mode": mode,
            "server_side": server_side,
            "server_at": server_at,
            "serves_detected": len(serves),
            "landings_detected": len(landings),
            "judgments": judgments,
        }, f, indent=2, ensure_ascii=False)

    print(f"[5/5] Output: {output_path}")
    print(f"      Log:   {log_path}")
    return judgments


def main():
    parser = argparse.ArgumentParser(description="Tennis in/out judge")
    parser.add_argument("--input", "-i", required=True, help="input video path")
    parser.add_argument("--output", "-o", default="outputs/result.mp4")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--mode", choices=["singles", "doubles"], default="singles",
                        help="单打/双打 (决定标定的是哪条边线)")
    parser.add_argument("--server-side", choices=["near", "far"], default="near",
                        help="发球方:near 我方,far 对方")
    parser.add_argument("--server-at", choices=["right", "left"], default="right",
                        help="发球员站位 (决定发球应落对角)")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    process_video(
        args.input, args.output,
        target_fps=args.fps,
        mode=args.mode,
        server_side=args.server_side,
        server_at=args.server_at,
    )


if __name__ == "__main__":
    main()
