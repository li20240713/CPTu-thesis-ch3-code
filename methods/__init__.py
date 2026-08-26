"""
methods 包 — 共享算法库（卷积核 + 工具 + 绘图格式）。
所有分析脚本统一从此处 import，禁止在脚本内重复定义核函数。
"""
from .proposed import (
    calculate_z50,
    calculate_k2,
    calculate_lambda_from_rho,
    proposed_kernel,
)
from .bd2018 import (
    bd2018_filter_weights,
    bd2018_forward_filter,
    bd2018_inverse_filter,
)
from .tl2025 import (
    tl2025_filter_weights,
    tl2025_forward_filter,
    tl2025_inverse_filter,
)
from .begemann import begemann_filter
from .utils import (
    DC_STANDARD,
    smooth_data,
    smooth_series,
    get_weights,
    predict_qp,
)

__all__ = [
    "calculate_z50", "calculate_k2", "calculate_lambda_from_rho", "proposed_kernel",
    "bd2018_filter_weights", "bd2018_forward_filter", "bd2018_inverse_filter",
    "tl2025_filter_weights", "tl2025_forward_filter", "tl2025_inverse_filter",
    "begemann_filter", "DC_STANDARD", "smooth_data", "smooth_series",
    "get_weights", "predict_qp",
]
