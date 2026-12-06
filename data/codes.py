"""A 股证券代码标准化工具（单一真源，纯标准库零依赖）。

此前 ``to_code6`` / ``to_code_std`` 驻留在 ``data.textmining.source_ths``，
导致 ``data.altdata`` 反向依赖 ``data.textmining``。2026-12-06 上提至此。
"""
from __future__ import annotations

__all__ = ["to_code6", "to_code_std"]


def to_code6(code: str) -> str:
    """标准代码（600519.SH / 000001.SZ / 430047.BJ）转 6 位纯数字。"""
    return str(code).split(".")[0].zfill(6)


def to_code_std(code6: str) -> str:
    """6 位代码补全为标准格式（按 A 股代码段推断交易所）。"""
    c = str(code6).zfill(6)
    if c[0] in ("6", "9", "5"):
        return f"{c}.SH"
    if c[0] in ("0", "2", "3"):
        return f"{c}.SZ"
    if c[0] in ("4", "8"):
        return f"{c}.BJ"
    return c
