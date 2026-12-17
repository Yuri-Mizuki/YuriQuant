"""统一日志初始化（库层真源）。

原先只在 ``scripts/common/cli_common.py`` 定义，但 ``evaluation`` 等库层包也要用它
（``evaluation.signal_ensemble``）——库不能反向依赖入口层，故上移到 ``config``。
``scripts.common.cli_common`` 仍对外提供 ``setup_logging``（其余 60 个入口从那里
导入），实现与常量以本模块为唯一真源。
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
LOG_DATEFMT = "%H:%M:%S"


def setup_logging(name: str, level: int = logging.INFO,
                  file: str | Path | None = None) -> logging.Logger:
    """统一日志配置（全项目同一格式），返回以 ``name`` 命名的 logger。

    ``file`` 非空时把该 logger 的日志同时写入文件（textmining 训练日志等场景；
    main() 解析参数后二次调用即可挂上文件句柄，重复调用不重复挂）。
    """
    if not logging.getLogger().handlers:
        if sys.stderr is None:
            logging.basicConfig(level=level, handlers=[logging.NullHandler()])
        else:
            logging.basicConfig(level=level, format=LOG_FORMAT, datefmt=LOG_DATEFMT)
    log = logging.getLogger(name)
    if file is not None and not any(
        isinstance(h, logging.FileHandler) and h.baseFilename == os.path.abspath(str(file))
        for h in log.handlers
    ):
        fh = logging.FileHandler(file, encoding="utf-8")
        fh.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATEFMT))
        log.addHandler(fh)
    return log
