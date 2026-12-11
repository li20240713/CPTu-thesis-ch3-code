"""
methods 包 — 兼容垫片（2026-12-11 目录英文化：实体包已更名 6_methods）。

Python 包名不能以数字开头，故保留本转发包：把旧导入名 methods 指向
6_methods 的模块对象，脚本内 from methods.xxx import ... 全部照常工作。
新代码建议直接写 from methods.xxx（经此垫片转发）或 importlib 动态加载。
"""
import importlib
import sys

sys.modules['methods'] = importlib.import_module('6_methods')
