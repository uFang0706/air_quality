# 尝试使用系统的Python环境运行脚本
import os
import sys

print(f"Python version: {sys.version}")
print(f"Current directory: {os.getcwd()}")

# 尝试导入matplotlib
try:
    import matplotlib
    print(f"Matplotlib version: {matplotlib.__version__}")
except ImportError:
    print("Matplotlib not found")

# 尝试运行一个简单的脚本
print("Running simple script...")
try:
    import matplotlib.pyplot as plt
    
    # 创建一个简单的图表
    x = [1, 2, 3, 4, 5]
    y = [2, 4, 6, 8, 10]
    
    plt.plot(x, y)
    plt.title("Test Plot")
    plt.xlabel("X")
    plt.ylabel("Y")
    
    # 保存图表
    plt.savefig("test_plot.png")
    print("Test plot saved as test_plot.png")
except Exception as e:
    print(f"Error: {e}")