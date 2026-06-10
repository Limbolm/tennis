# Tennis AI - 网球出界判定

用 YOLOv8n + 单应性校正 + 发球检测,从手机拍摄的网球视频中自动识别落点,判断界内/出界。
支持普通回合和发球回合,支持单/双打。

## 项目结构

`
tennis/
+- src/
|  +- video_loader.py    # 视频抽帧
|  +- calibration.py     # 手动标定 (4 点: 单打线或双打线)
|  +- ball_detect.py     # YOLOv8n 球检测
|  +- track_and_land.py  # 卡尔曼追踪 + 落点检测 (含反弹过滤)
|  +- serve_detector.py  # 发球自动检测 (抛球特征)
|  +- court_model.py     # 球场几何 + 普通/发球判定
|  +- judge_and_viz.py   # 出界判定 + 可视化
+- main.py               # 流水线主入口
+- requirements.txt
+- data/                 # 临时数据
+- models/               # 模型权重
+- outputs/              # 生成的标注视频 + JSON 日志
+- tests/                # 单元测试
`

## 安装

`ash
cd D:\dev\project\tennis
pip install -r requirements.txt
`

## 使用

`ash
# 单打,我方发球
python main.py --input match.mp4 --output outputs/result.mp4 --mode singles --server-side near --server-at right

# 双打
python main.py --input match.mp4 --mode doubles
`

参数说明:
- --mode: singles (默认) 或 doubles,决定标定 4 个点对应单打线还是双打线
- --server-side: 
ear 我方发球, ar 对方发球
- --server-at: ight left 发球员站位 (决定发球应落对角)
- --fps: 抽帧率,默认 15

### 标定步骤

弹出首帧后,按以下顺序点击 4 个角点:
- **单打模式**: 我方底线左 -> 我方底线右 -> 对方底线右 -> 对方底线左
- **双打模式**: 同样 4 个点,但点的是双打边线 (外沿)

按  重置, q 退出。

### 自动识别发球

程序会自动检测抛球动作,识别出的发球回合会用以下规则判定:
- 必须落在对角发球区 (中线另一侧)
- 必须在发球线和对方底线之间
- 落同侧 = 踩线失误 (OUT)

## 调参要点

| 参数 | 文件 | 默认 | 说明 |
|------|------|------|------|
| conf | src/ball_detect.py | 0.25 | YOLO 球检测置信度 |
| max_distance | src/track_and_land.py | 120 | 追踪最大像素位移 |
| window | src/track_and_land.py | 4 | 落点检测窗口 |
| min_rebound_ratio | src/track_and_land.py | 0.5 | 弹跳过滤阈值 |

## 后续路线

- 用网球数据 fine-tune YOLOv8n
- TFLite / CoreML 导出 -> Flutter / Swift 端侧 App
- 加入球员检测、回合统计、出界热力图
