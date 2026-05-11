@echo off
set PYTHON_EXE=C:\Users\34706\AppData\Local\Microsoft\WindowsApps\python.exe

if exist "%PYTHON_EXE%" (
    echo 正在运行Notebook主题图表生成脚本...
    "%PYTHON_EXE%" generate_nb_themes.py
    echo 正在运行Notebook库图表生成脚本...
    "%PYTHON_EXE%" generate_nb_libs.py
    echo 正在运行思维导图生成脚本...
    "%PYTHON_EXE%" generate_mindmap_pipeline.py
    echo 正在运行GraphPrompt架构图生成脚本...
    "%PYTHON_EXE%" generate_graphprompt_architecture.py
    echo 正在运行LSTM架构图生成脚本...
    "%PYTHON_EXE%" generate_lstm_architecture.py
    echo 正在运行GCN+GRU架构图生成脚本...
    "%PYTHON_EXE%" generate_gcn_gru_architecture.py
    echo 所有脚本运行完成！
) else (
    echo Python未找到
)

pause