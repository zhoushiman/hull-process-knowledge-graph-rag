"""船体总装工艺知识图谱 · 轻量检索与问答支持。

只有标准库依赖；重型 openPangu 抽取逻辑在可选模块 ``hullkg.pipeline`` 中。
"""
from .data import DEFAULT_DATA, REVIEWED_DATA, load_runtime_triples, load_triples, graph_stats

__all__ = ["DEFAULT_DATA", "REVIEWED_DATA", "load_runtime_triples", "load_triples", "graph_stats"]
__version__ = "1.0.0"

