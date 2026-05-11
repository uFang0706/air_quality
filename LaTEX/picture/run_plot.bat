@echo off
set PYTHON_EXE=C:\Users\34706\AppData\Local\Microsoft\WindowsApps\python.exe

if exist "%PYTHON_EXE%" (
    echo 正在运行Python脚本...
    "%PYTHON_EXE%" generate_ablation_plot.py
) else (
    echo Python未找到
)

pause
