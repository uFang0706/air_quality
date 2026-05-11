"""
导入任意子模块 ``aq.*`` 时会配置 Matplotlib 中文字体（微软雅黑/黑体等），
避免标题、图例出现方块字；参见 ``aq.plotting.setup_matplotlib_chinese``。
"""

from __future__ import annotations

try:
    from aq.plotting import setup_matplotlib_chinese

    setup_matplotlib_chinese()
except ImportError:
    pass

__all__: list[str] = []

