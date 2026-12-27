@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ============================================================
echo   SignBridge Studio - 手语通 (PyTorch GPU 三分支加速版)
echo   基于手势识别技术的手语翻译系统 · 200核心词 + 26汉语指拼字母
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 goto :no_python

echo [1/3] 正在检查 Python 与 PyTorch GPU 运行环境...
python -c "import fastapi, uvicorn, numpy, scipy, sklearn, websockets, torch; dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'; print('      PyTorch', torch.__version__, '| 计算设备:', dev)"
if errorlevel 1 goto :install_deps
goto :check_models

:install_deps
echo       首次运行或缺少依赖，正在自动安装 requirements.txt (清华镜像加速)...
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if not errorlevel 1 goto :check_models
echo       镜像安装失败，尝试使用默认官方源安装...
python -m pip install -r requirements.txt
if errorlevel 1 goto :deps_failed

:check_models
if not exist "models\csl_cnn_weights.pt" goto :train_models
if not exist "models\csl_dual_cnn_weights.pt" goto :train_models
if not exist "models\csl_fingerspell_weights.pt" goto :train_models
echo [2/3] 已加载预训练三分支 PyTorch 模型 (66单手 + 134双手 + 26指拼字母)。
goto :start_server

:train_models
echo [2/3] 未检测到完整预训练模型，正在自动联合训练三分支模型...
python -m backend.ml.train
if errorlevel 1 goto :train_failed

:start_server
echo [3/3] 正在检查 8000 端口并启动最新服务 http://127.0.0.1:8000 ...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }" >nul 2>nul
timeout /t 1 /nobreak >nul
echo       服务就绪后将自动打开浏览器；关闭本窗口即可停止服务。
echo ============================================================
set SIGNBRIDGE_OPEN_BROWSER=1
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
echo.
echo [提示] 服务已停止。
pause
exit /b 0

:no_python
echo [错误] 未检测到 Python，请先安装 Python 3.10 ~ 3.12
echo        安装时请务必勾选 "Add python.exe to PATH"！
echo        下载地址: https://www.python.org/downloads/
echo.
pause
exit /b 1

:deps_failed
echo [错误] 依赖安装失败，请检查网络或手动执行: pip install -r requirements.txt
echo.
pause
exit /b 1

:train_failed
echo [错误] 模型训练失败，请查看上方报错信息。
echo.
pause
exit /b 1
