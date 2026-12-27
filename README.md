# 手语通 · SignBridge Studio（单双手实时手语翻译系统）

本系统围绕 **《基于手势识别技术的手语翻译系统设计》** 构建，支持 **单手 21 点 + 双手 42 点实时识别**、**126 词大容量词典（66 单手 + 60 双手，含数字 0~10 及百/千/万全套）**、**本地内置 MediaPipe Hands 离线追踪**、**CSL 语法重排实时翻译** 与 **极简简色风交互界面**。

## 快速启动

### 方式一：一键启动（Windows 推荐）
解压后直接双击 `start.bat`，将自动检测/安装依赖、加载预训练单双手模型并打开 `http://127.0.0.1:8000`。

### 方式二：命令行启动（Windows / macOS / Linux）
```bash
cd sign_language_system

# 1. 安装依赖（国内推荐清华源）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2.（可选）重新训练 66 类单双手双分支 1D-CNN 模型（已内置权重可直接跳过）
python -m backend.ml.train

# 3. 启动 FastAPI 服务
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 4.（可选）运行自动化测试
python -m unittest discover -s tests -v
```

## 核心特性
- **单双手双分支识别引擎**：90 维单手几何特征（66 类，验证准确率 96.05%）+ 200 维顺序/镜像不变双手交互特征（60 类对称/非对称双手词 + 独立双姿自动回退，验证准确率 98.53%）。
- **离线内置摄像头追踪**：已本地打包 `@mediapipe/hands` 全套 JS/WASM/TFLite 模型，开启摄像头无需依赖外网 CDN，打开即用；同时支持 100% 离线虚拟单双手仿真演示。
- **实时 CSL 语法翻译**：支持话题前置（OSV）与动词后置（SOV）语序重排、0~10 数词量词补全、单双手实时联动字幕、中文语音播报及 SQLite 历史记录。
- **自定义少样本录入与评测看板**：支持单手/双手自定义手势 5 帧即时注册，并内置单手（66 类）/双手（61 类）双模型训练曲线与混淆矩阵可视化。
