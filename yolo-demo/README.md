# 多路视频分析（YOLO Demo）

**多路视频分析（YOLO Demo）** 是一个 SpacemiT K3 RISC-V 平台的本地实时视频分析应用。应用可同时处理 4、9 或 12 路视频，利用 K3 的 VPU、GPU 和 AI 推理能力完成视频解码、图像前处理、YOLO 推理与结果展示。所有推理数据均在设备本地处理。

## 当前能力

- **多路并行分析**：支持 4、9、12 路视频网格显示和逐通道统计
- **硬件加速**：使用 MPP/VPU 解码、GPU OpenCL 前处理和 SpaceMIT EP 推理
- **低复制流水线**：OpenCL 直接导入 NV12 dma-buf，并通过预分配 tensor 槽向 ORT 交付数据
- **过载保护**：每通道采用 latest-only 队列和跨通道轮询，负载较高时优先处理新帧
- **多模型支持**：支持目标检测、人脸、手势、火焰、姿态估计和实例分割模型
- **实时状态监控**：显示各通道 FPS、检测数和端到端延迟
- **本地运行**：模型和推理结果无需上传云端

## 当前限制

- 当前仓库只完整实现了本地文件输入，暂未支持 RTSP/RTMP/HTTP 网络源。

## 运行架构

```text
本地视频文件
    │
    ├─ Demux
    │
    └─ MPP/VDEC: H.264/H.265/MJPEG → NV12 dma-buf
                                  │
                                  ├─ VDEC 固定缩放到 640×360
                                  │
                                  ▼
                     Pipeline::onFrame(channel)
                       │                  │
                       │                  └─ 算法限帧 infer_stride
                       │                                │
                       ▼                                ▼
              DisplayFrameHandoff            每通道输入队列（深度 1）
              latest-only + display_fps                 │
                       │                                ▼
                       ▼                       2 个 OpenCL 前处理线程
              OpenGL NV12 显示                 NV12 dma-buf import
                                              → RGB/BGR
                                              → letterbox
                                              → normalize
                                              → NCHW float tensor
                                                        │
                                                        ▼
                                              每通道 ready 队列（深度 1）
                                                        │
                                                        ▼
                                          N 个 InferenceDispatcher 线程
                                          N 个独立 ORT Session
                                          SpaceMIT EP 同步 Run
                                                        │
                                                        ▼
                                          每通道独立 postLoop
                                          阈值过滤 → class-aware NMS
                                          → letterbox 坐标还原
                                                        │
                                  ┌─────────────────────┴────────────────────┐
                                  ▼                                          ▼
                           检测框叠加                                  性能统计面板
```

## 关键实现

```text
yolo-demo/
├── CMakeLists.txt
├── configs/
│   └── default.yaml
├── assets/
│   ├── 1.mp4 ... 7.mp4
│   ├── yolov5/       # yolov5n/s、gesture
│   ├── yolov5_face/  # yolov5n-face
│   ├── yolov8/       # yolov8n/s/m、fire
│   ├── yolov8_pose/  # yolov8n/s-pose
│   ├── yolov8_seg/   # yolov8n/s-seg
│   ├── yolov11/      # yolo11n/s，9 个 DFL 输出
│   ├── yolo12/       # yolo12n
│   └── yolo26/       # yolo26n，端到端 NMS 输出
├── tests/
│   ├── frame_rate_limiter_test.cpp
│   ├── preprocess_scheduler_test.cpp
│   ├── model_catalog_test.cpp
│   └── postprocessor_test.cpp
└── src/
    ├── app/
    │   ├── application.*              # 生命周期和 UI/流水线协调
    │   └── config.*                   # YAML 配置
    ├── core/
    │   ├── file_source.*              # Demux、VDEC、循环播放
    │   ├── pipeline.*                 # 显示/算法分流和限帧
    │   ├── display_frame_handoff.*    # 显示 latest-only 交接
    │   ├── preprocess_stage.*         # 两线程前处理和队列背压
    │   ├── preprocess_scheduler.*     # 前处理通道公平选择
    │   ├── inference_dispatcher.*     # 多 Session 轮询调度
    │   ├── inference_worker.*         # ORT Run、输出槽和后处理队列
    │   ├── model_catalog.*            # 模型路径、输出选择和后处理类型
    │   ├── model_manager.*            # 模型可用性和切换
    │   ├── postprocessor.*            # 零拷贝 tensor view 后处理
    │   └── perf_stats.*               # 分阶段性能统计
    ├── ui/
    │   ├── main_window.*
    │   ├── video_grid.*
    │   ├── gl_video_widget.*
    │   ├── control_panel.*
    │   └── stats_panel.*
    └── utils/
        ├── nv12_opencl_preprocessor.* # dma-buf OpenCL 前处理和 tensor 池
        └── logger.*
```

## 性能数据

本次数据为 12 路实测结果，使用1920×1080 H.264 YUV420P 的视频文件作为输入源：

| 模型 | VPU+GPU 带宽 | DDR 总带宽 | 平均每路帧率 | 总帧率 |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n | 2438.97 MB/s | 21716.34 MB/s | 11.19 FPS | 134.29 FPS |
| YOLOv8s | 2137.83 MB/s | 20712.64 MB/s | 6.48 FPS | 77.74 FPS |
| YOLOv8m | 1947.73 MB/s | 18988.03 MB/s | 3.27 FPS | 39.23 FPS |
| YOLOv11n | 2289.96 MB/s | 19085.08 MB/s | 8.48 FPS | 101.81 FPS |
| YOLOv11s | 2083.27 MB/s | 19678.14 MB/s | 5.28 FPS | 63.38 FPS |
| YOLOv12n | 2077.22 MB/s | 18389.45 MB/s | 5.06 FPS | 60.76 FPS |
| YOLO26n | 2304.99 MB/s | 18774.13 MB/s | 8.68 FPS | 104.18 FPS |
| YOLOv5n | 2445.23 MB/s | 20476.51 MB/s | 11.28 FPS | 135.35 FPS |
| YOLOv5s | 2171.69 MB/s | 20613.31 MB/s | 6.87 FPS | 82.46 FPS |
| YOLOv5n-face  | 2033.63 MB/s | 21465.51 MB/s | 4.83 FPS | 57.90 FPS |
| YOLOv5-gesture | 2262.16 MB/s | 18901.93 MB/s | 8.11 FPS | 97.33 FPS |
| YOLOv8-fire | 2129.87 MB/s | 19231.10 MB/s | 6.01 FPS | 72.06 FPS |
| YOLOv8n-seg | 2245.16 MB/s | 19178.61 MB/s | 8.21 FPS | 98.56 FPS |
| YOLOv8s-seg | 2053.98 MB/s | 19468.00 MB/s | 4.86 FPS | 58.29 FPS |
| YOLOv8n-pose | 2308.58 MB/s | 21477.32 MB/s | 9.32 FPS | 111.78 FPS |
| YOLOv8s-pose | 2106.10 MB/s | 21119.24 MB/s | 5.80 FPS | 69.59 FPS |

## 构建

安装依赖：

```bash
sudo apt install -y \
  build-essential cmake pkg-config \
  qtbase5-dev libqt5opengl5-dev \
  libopencv-dev libyaml-cpp-dev \
  opencl-headers ocl-icd-opencl-dev \
  libgles-dev mpp \
  spacemit-onnxruntime
```

### CMake

```bash
cd /root/release/yolo-demo

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON

cmake --build build -j8
ctest --test-dir build --output-on-failure
```

可执行文件：

```text
/root/release/yolo-demo/build/yolo-demo
```

### Debian 包

```bash
cd /root/release/yolo-demo
sudo apt build-dep .
dpkg-buildpackage -us -uc -b
sudo dpkg -i ../yolo-demo_*.deb
```

安装规则会把：

- 程序安装到 `/usr/bin/yolo-demo`
- 配置安装到 `/usr/share/yolo-demo/configs`
- 模型和视频安装到 `/usr/share/yolo-demo`

## 模型与视频目录

默认配置使用：

```text
/usr/share/yolo-demo/yolov8/yolov8n.q.onnx
/usr/share/yolo-demo/yolov11/yolo11n.q.onnx
/usr/share/yolo-demo/yolov11/yolo11s.q.onnx
/usr/share/yolo-demo/yolo12/yolo12n.q.onnx
/usr/share/yolo-demo/yolo26/yolo26n.q.onnx
/usr/share/yolo-demo/yolov5/yolov5n.q.onnx
/usr/share/yolo-demo/yolov5/yolov5s.q.onnx
/usr/share/yolo-demo/yolov5/yolov5_gesture.q.onnx
/usr/share/yolo-demo/yolov5_face/yolov5n-face_cut.q.onnx
/usr/share/yolo-demo/yolov8/yolov8_fire.q.onnx
/usr/share/yolo-demo/yolov8_pose/yolov8n-pose.q.onnx
/usr/share/yolo-demo/yolov8_pose/yolov8s-pose.q.onnx
/usr/share/yolo-demo/yolov8_seg/yolov8n-seg.q.onnx
/usr/share/yolo-demo/yolov8_seg/yolov8s-seg.q.onnx
/usr/share/yolo-demo/1.mp4
...
/usr/share/yolo-demo/7.mp4
```

这是因为：

```yaml
model:
  cache_dir: /usr/share/yolo-demo

streams:
  sources:
    - /usr/share/yolo-demo/1.mp4
```

从源码目录直接运行时，也必须确保这些安装路径存在，或者复制并修改一份 YAML 指向实际文件。

模型来自 `https://archive.spacemit.com/spacemit-ai/model_zoo/vision/`，
文件校验值记录在 `assets/MODELS.sha256`。

模型二进制不纳入 Git。源码目录下载和系统目录部署分别使用：

```bash
./scripts/download_models.sh
sudo ./scripts/download_models.sh /usr/share/yolo-demo
```

| 模型 ID | 模型文件 | 输出布局 |
| --- | --- | --- |
| `yolov11n` | `yolov11/yolo11n.q.onnx` | 3 组 box / class / score-sum DFL 分支，共 9 个输出 |
| `yolov11s` | `yolov11/yolo11s.q.onnx` | 3 组 box / class / score-sum DFL 分支，共 9 个输出 |
| `yolov12n` | `yolo12/yolo12n.q.onnx` | `[1, 84, 8400]` |
| `yolo26n` | `yolo26/yolo26n.q.onnx` | `[1, 300, 6]`，模型内已执行 NMS |
| `yolov5n` | `yolov5/yolov5n.q.onnx` | `[1, 84, 8400]` |
| `yolov5s` | `yolov5/yolov5s.q.onnx` | `[1, 84, 8400]` |
| `yolov5n-face` | `yolov5_face/yolov5n-face_cut.q.onnx` | 3 个 `[1,3,H,W,16]` 原始检测头 |
| `yolov5-gesture` | `yolov5/yolov5_gesture.q.onnx` | `[1,25200,24]`，objectness 与 19 类分数 |
| `yolov8-fire` | `yolov8/yolov8_fire.q.onnx` | 3 组 box / class / score-sum DFL 分支，共 9 个输出 |
| `yolov8n-pose` | `yolov8_pose/yolov8n-pose.q.onnx` | `[1, 56, 8400]`，17×3关键点 |
| `yolov8s-pose` | `yolov8_pose/yolov8s-pose.q.onnx` | `[1, 56, 8400]`，17×3关键点 |
| `yolov8n-seg` | `yolov8_seg/yolov8n-seg.q.onnx` | 13输出：DFL检测头、mask coefficient、prototype |
| `yolov8s-seg` | `yolov8_seg/yolov8s-seg.q.onnx` | 13输出：DFL检测头、mask coefficient、prototype |

## 运行

### 本机桌面运行

```bash
cd /root/release/yolo-demo
./build/yolo-demo -c configs/default.yaml
```

程序显示窗口后会自动调用 `onStart()`，无需额外设置自动启动环境变量。

### 通过 SSH 连接已有 Wayland 会话

变量必须匹配当前桌面用户和 compositor。当前板上常用示例：

```bash
cd /root/release/yolo-demo

QT_QPA_PLATFORM=wayland \
QT_WAYLAND_SHELL_INTEGRATION=xdg-shell \
WAYLAND_DISPLAY=wayland-0 \
XDG_RUNTIME_DIR=/run/user/1000 \
DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus \
./build/yolo-demo -c configs/default.yaml
```

如果桌面用户 UID 不是 1000，需要替换 `XDG_RUNTIME_DIR` 和 DBus 地址。

### 命令行参数

```text
-c, --config <path>   配置文件
-l, --layout <num>    布局路数；当前有效值为 4、9、12
-m, --model <id>      模型 ID
-h, --help
-v, --version
```

示例：

```bash
./build/yolo-demo -c configs/default.yaml -l 12 -m yolov11n
```

可用模型 ID：`yolov5n`、`yolov5s`、`yolov8n`、`yolov8s`、
`yolov8m`、`yolov11n`、`yolov11s`、`yolov12n`、`yolo26n`、
`yolov5n-face`、`yolov5-gesture`、`yolov8-fire`、`yolov8n-pose`、
`yolov8s-pose`、`yolov8n-seg`、`yolov8s-seg`。

### 自动化环境变量

程序始终自动启动流水线。以下变量用于自动测试：

| 环境变量 | 作用 |
| --- | --- |
| `YOLO_AUTOSWITCH_MS` | 启动多少毫秒后切换布局 |
| `YOLO_AUTOSWITCH_LAYOUT` | 与上项配套，目标布局 |
| `YOLO_AUTOQUIT_MS` | 启动多少毫秒后停止流水线并退出 |
| `YOLO_LOG_RESULT_DETAILS` | 输出检测数、关键点数和实例轮廓数，用于功能验证 |

示例：

```bash
YOLO_AUTOSWITCH_MS=10000 \
YOLO_AUTOSWITCH_LAYOUT=9 \
YOLO_AUTOQUIT_MS=30000 \
./build/yolo-demo -c configs/default.yaml
```

## 配置说明

### 生效字段

| 字段 | 说明 |
| --- | --- |
| `streams.layout` | 启动通道数，受 source 数量限制 |
| `streams.sources` | 本地文件路径；URL 输入需要外部接入 |
| `model.id` | 启动模型 ID |
| `model.cache_dir` | 模型根目录 |
| `model.conf_threshold` | 置信度阈值 |
| `model.iou_threshold` | NMS IoU 阈值 |
| `inference.num_sessions` | 并行 ORT Session/推理线程数量 |
| `inference.intra_threads` | `SPACEMIT_EP_INTRA_THREAD_NUM` |
| `inference.infer_fps` | 算法送帧目标；0 表示每个解码帧都送算法 |
| `preprocess.image_size` | OpenCL 输出和模型输入尺寸 |
| `preprocess.pixel_format` | `RGB` 或 `BGR` |
| `preprocess.normalize` | 是否执行归一化 |
| `preprocess.mean/std` | 三通道归一化参数 |
| `preprocess.letterbox` | 是否保持宽高比 |
| `preprocess.letterbox_color` | padding 颜色 |
| `postprocess.max_detections` | 单帧最多保留框数 |
| `postprocess.min_box_size` | 最小检测框尺寸 |
| `postprocess.keypoint_threshold` | Pose关键点可见度阈值 |
| `postprocess.class_filter` | 只计算指定类别；空数组表示全部类别 |
| `display.mode` | `video` 或 `stats` |
| `display.draw_detections` | 是否绘制检测框 |
| `performance.decode_fps` | 本地文件解码节奏 |
| `performance.display_fps` | 显示通路刷新上限 |
| `performance.stats_interval_ms` | PIPE/PERF 日志统计周期 |

`infer_fps` 使用整数 stride：

```text
infer_stride = decode_fps / infer_fps
```

例如 `decode_fps=25`、`infer_fps=10` 时，实际 stride 为 2，算法输入约为 12.5 FPS，而不是精确的 10 FPS。

### 当前保留但未生效的字段

以下字段会被解析或仍出现在 YAML 中，但当前执行路径没有使用：

- `inference.num_threads`
- `inference.providers`：当前始终尝试初始化 SpaceMIT EP
- `inference.queue_size`：实际输入/ready 队列采用固定 latest-only 深度
- `inference.skip_frames`：当前 `Config` 没有读取该字段
- `postprocess.nms_type`：当前始终使用 OpenCV class-aware `NMSBoxes`
- `postprocess.tracker.*`
- `model.config_dir`
- `display.fps_overlay`
- `display.bbox_thickness`
- `display.label_font_size`
- `display.color_palette`

## TCM 与并行配置

SpaceMIT EP 会为推理线程申请 TCM。当前代码要求：

```text
num_sessions × intra_threads <= 8
```

默认推荐：

```yaml
inference:
  num_sessions: 8
  intra_threads: 1
```

启动前查看 TCM 状态：

```bash
spacemit-tcm-smi
```

如果出现：

```text
tcm buffer acquire failed for core id ...
```

先确认没有其他推理进程占用 TCM。只有在确认没有活动推理进程时，才可以执行：

```bash
spacemit-tcm-smi -c
```

不要在 `yolo-demo` 或其他推理程序运行时清理 TCM。

## 性能日志

### PIPE

```text
PIPE ch=0 decoded_fps=... alg_in_fps=... infer_stride=... frame_id=...
```

- `decoded_fps`：VDEC 输出帧率。
- `alg_in_fps`：送入算法通路的帧率。
- `infer_stride`：算法抽帧步长。

### PERF

```text
PERF ch=0 fps=... decode_q=... pre_wait=... pre=...
infer_q=... sess_idle=... run_active=... infer=...
out_copy=... post=... total=... det=...
ort_setup=... ort_run=...
```

- `fps`：该通道完成后处理并回调的 FPS。
- `decode_q`：从 Pipeline 入队到 PreprocessStage 接收的等待。
- `pre_wait`：前处理输入队列等待。
- `pre`：OpenCL 前处理耗时。
- `infer_q`：ready 队列等待可用 Session 的时间。
- `sess_idle`：该 Session 上一次完成到本次开始的空闲时间。
- `run_active`：本次 Run 开始时的并发推理数。
- `infer`：ORT tensor setup + `Session::Run` 总耗时。
- `ort_setup`：创建/绑定 ORT tensor 的耗时。
- `ort_run`：`Session::Run` 耗时。
- `out_copy`：输出复制耗时；固定输出槽路径应为 0。
- `post`：阈值过滤、NMS 和坐标还原耗时。
- `total`：各阶段累计端到端时延。
- `det`：当前帧最终检测框数量。

12 路总推理 FPS 应对 12 个通道最新的 `PERF fps` 求和，不能使用解码帧率代替。

## 常见问题

### 启动后提示找不到模型？

确认模型文件已经安装，并检查 `model.cache_dir`。例如 YOLOv8 Nano 的默认路径为：

```text
/usr/share/yolo-demo/yolov8/yolov8n.q.onnx
```

### 界面没有视频？

- 确认 **启用视频显示** 已勾选
- 确认配置中的本地视频路径存在
- 确认当前运行在 Bianbu 图形桌面会话中
- 通过 SSH 启动时，检查 `WAYLAND_DISPLAY` 和 `XDG_RUNTIME_DIR`

### 多路延迟持续升高？

- 使用更小的模型
- 降低 `infer_fps` 或 `decode_fps`
- 关闭视频显示，观察是否为显示带宽造成的瓶颈
- 检查系统中是否还有其他 AI 推理任务占用 TCM

### 出现 `tcm buffer acquire failed`？

先查看 TCM 状态：

```bash
spacemit-tcm-smi
```

清理 TCM：

```bash
spacemit-tcm-smi -c
```

不要在 `yolo-demo` 或其他推理程序运行时清理 TCM。

### MPP 打印多个 `/dev/videoX is not a M2M device`？

MPP 启动时会扫描视频节点。只要后续能够找到有效解码设备并成功创建 VDEC channel，这类扫描日志不一定表示启动失败。
