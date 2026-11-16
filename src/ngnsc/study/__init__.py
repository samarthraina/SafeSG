"""Sharded paired graph-evolution study: selection, layout, metrics, analysis and reporting.

CPU-only modules. Model work is done by the existing launchers, orchestrated by
``scripts/study.py``; nothing here imports torch, transformers or vLLM.
"""
