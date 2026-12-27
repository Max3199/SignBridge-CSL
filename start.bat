@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ============================================================
echo   手语通 · SignBridge Studio
echo   基于手势识别技术的手语翻译系统
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.10 ~ 3.12
    echo        安装时请务必勾选 "Add python.exe to PATH"！
    echo        下载地址: https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

echo [1/3] 正在检查 Python 运行依赖...
python -c "import fastapi, uvicorn, numpy, scipy, sklearn, websockets" >nul 2>nul
if errorlevel 1 (
    echo       首次运行或缺少依赖，正在自动安装 requirements.txt（清华镜像加速）...
    python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo       镜像安装失败，尝试使用默认官方源安装...
        python -m pip install -r requirements.txt
        if errorlevel 1 (
            echo [错误] 依赖安装失败，请检查网络或手动执行: pip install -r requirements.txt
            pause
            exit /b 1
        )
    )
) else (
    echo       依赖检查通过！
)

if not exist "models\csl_cnn_weights.npz" (
    echo [2/3] 未检测到预训练模型，正在自动训练 126 类单双手 1D-CNN 模型...
    python -m backend.ml.train
) else if not exist "models\csl_dual_cnn_weights.npz" (
    echo [2/3] 未检测到双手预训练模型，正在自动训练 126 类单双手 1D-CNN 模型...
    python -m backend.ml.train
) else (
    echo [2/3] 已加载预训练 126 类单双手双分支 1D-CNN 模型（66 单手 + 60 双手）。
)

echo [3/3] 正在启动服务 http://127.0.0.1:8000 ...
echo       服务启动后将自动打开浏览器；关闭本窗口即可停止服务。
echo ============================================================
start "" cmd /c "timeout /t 2 /nobreak >nul && start "" "http://127.0.0.1:8000""
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
