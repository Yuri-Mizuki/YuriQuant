"""Windows 计划任务注册收口 + 调度体检（单一真源）。

为什么需要它
------------
2026-09-21 之前，任务注册逻辑在 ``alla_daily_rank`` / ``fetch_altdata_daily`` /
已归档的 ``daily_pipeline`` **三处各实现一遍**，且全部走 ``schtasks /Create`` 的
**裸参数**形式（``/SC DAILY /ST HH:MM /TR "..."``）。裸建的任务继承 Windows
默认设置，其中两条是致命的：

    <DisallowStartIfOnBatteries>true</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>true</StopIfGoingOnBatteries>

2026-09-21 实测：三个 YuriQuant 任务**同日同码**被杀
（``-1073741510`` = ``0xC000013A``），且分别使用系统 py312 与 ``.venv`` 两种
解释器 ⇒ 排除脚本/环境因素，指向任务宿主的统一终止。

本模块把注册收口到一处，并**改用 XML 定义导入**（``schtasks /Create /XML``）：

1. 显式写死上述两条为 ``false``，另设 ``StartWhenAvailable=true`` /
   ``ExecutionTimeLimit=PT3H`` / ``MultipleInstancesPolicy=IgnoreNew``；
2. 解释器 / 脚本 / 附加参数 / 工作目录集中登记在 ``config/schedule.yaml``，
   重注册不再是"照着文档手敲一行、漏一个参数就切口径"；
3. XML 文本节点里的引号**原样保留**，绕开 ``/TR`` 的**多层转义静默降级**坑
   （``fetch_altdata_daily._tr`` docstring 记录的那个：任务注册"成功"、列表也
   看得见，但运行时 Python 收到带反斜杠的路径直接失败）；
4. ``doctor`` 一条命令出体检表：登记↔系统漂移 / ``LastTaskResult`` / 产物新鲜度
   —— "任务显示已运行、结果码非 0、产物零更新"这种静默失败当场可见。

用法::

    from scripts.common.task_scheduler import install_task

    print(install_task(
        task_name="YuriQuant X",
        command=str(PY),
        arguments=f'"{SCRIPT}"',
        time_str="17:30",
        description="...",
        working_dir=str(ROOT),
    ))

CLI::

    python -m scripts.common.task_scheduler doctor            # 调度体检
    python -m scripts.common.task_scheduler list              # 系统里的 YuriQuant 任务
    python -m scripts.common.task_scheduler show <key>        # 打印登记项的 XML
    python -m scripts.common.task_scheduler install <key>     # 按登记表重注册
    python -m scripts.common.task_scheduler remove <key|任务名>
"""
from __future__ import annotations

import argparse
import glob as _glob
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape as _esc

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import expand_env  # noqa: E402  （导入即加载仓库内 .env，供 ${VAR} 展开取用）

#: 本项目任务名的统一前缀（doctor 反向漂移检测按它扫系统）
TASK_PREFIX = "YuriQuant"

#: 单一登记表
SCHEDULE_PATH = ROOT / "config" / "schedule.yaml"

_XML_NS = "{http://schemas.microsoft.com/windows/2004/02/mit/task}"

__all__ = [
    "SCHEDULE_PATH",
    "TASK_PREFIX",
    "build_task_xml",
    "doctor",
    "install_from_registry",
    "install_task",
    "list_project_tasks",
    "load_schedule",
    "query_task_xml",
    "remove_task",
    "run_schtasks",
    "task_runtime_status",
]


# ---------------------------------------------------------------------------
# schtasks 调用与解码
# ---------------------------------------------------------------------------
def _decode(raw: bytes) -> str:
    """按编码逐个尝试解码 schtasks 输出。

    中文 Windows 下 ``/FO LIST`` 输出 GBK，``/XML`` 输出 UTF-16LE（带 BOM）。
    ``text=True``（默认 utf-8）会 UnicodeDecodeError —— 而任务其实已经建好了，
    异常栈把成功回显吞掉，看起来像注册失败（2026-09-17 踩过）。
    """
    if not raw:
        return ""
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16").lstrip("\ufeff")
    for enc in ("utf-8-sig", "utf-8", "gbk", "cp1252"):
        try:
            text = raw.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
        if "\x00" in text:  # 解出大量 NUL 说明选错了编码（典型是 UTF-16 被当 UTF-8）
            continue
        return text.lstrip("\ufeff")
    return raw.decode("utf-8", errors="replace")


def run_schtasks(cmd: str, *, timeout: int = 60) -> tuple[int, str]:
    """跑 schtasks，返回 ``(returncode, 解码后的输出)``。"""
    proc = subprocess.run(cmd, shell=True, capture_output=True, timeout=timeout)
    raw = (proc.stdout or b"") + (proc.stderr or b"")
    return proc.returncode, _decode(raw).strip()


# ---------------------------------------------------------------------------
# XML 构造
# ---------------------------------------------------------------------------
_DAILY_TRIGGER = """    <CalendarTrigger>
      <StartBoundary>{start}</StartBoundary>
      <Enabled>true</Enabled>
      <ScheduleByDay>
        <DaysInterval>{interval}</DaysInterval>
      </ScheduleByDay>
    </CalendarTrigger>"""

_MINUTE_TRIGGER = """    <TimeTrigger>
      <StartBoundary>{start}</StartBoundary>
      <EndBoundary>{end}</EndBoundary>
      <Enabled>true</Enabled>
      <Repetition>
        <Interval>PT{minutes}M</Interval>
        <StopAtDurationEnd>false</StopAtDurationEnd>
      </Repetition>
    </TimeTrigger>"""

_TASK_TEMPLATE = """<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>{description}</Description>
  </RegistrationInfo>
  <Triggers>
{triggers}
  </Triggers>
  <Principals>
    <Principal id="Author">
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <!-- 2026-10-15 加固：10-12~14 连续三晚任务死于会话撕裂（InteractiveToken +
         用户 17:30 断连/系统 18:01 入睡，rc=0xC000013A/0xC0000142/0xC0000409 三种死法
         同源）。失败后 30 分钟 ×3 次任务级重试（脚本内已有数据更新 3 次重试，管不到
         主进程被杀）+ 唤醒运行（机器已睡时拉起来跑）。 -->
    <RestartOnFailure>
      <Interval>PT30M</Interval>
      <Count>3</Count>
    </RestartOnFailure>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>true</WakeToRun>
    <ExecutionTimeLimit>{execution_limit}</ExecutionTimeLimit>
    <Priority>7</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{command}</Command>
      <Arguments>{arguments}</Arguments>{workdir}
    </Exec>
  </Actions>
</Task>
"""


def build_task_xml(
    task_name: str,
    command: str,
    arguments: str = "",
    time_str: str = "17:30",
    *,
    description: str = "",
    working_dir: str = "",
    execution_limit: str = "PT3H",
    schedule: str = "daily",
    days_interval: int = 1,
    every_minutes: int = 10,
    end_time: str = "21:00",
    start_date: str | None = None,
) -> str:
    """构造任务 XML（UTF-16 文本内容，由 :func:`install_task` 落盘）。

    关键是在 ``<Settings>`` 里把两条电池条件显式关掉 —— 这是 2026-09-21
    三个任务同日全灭的头号嫌疑，也是"裸建"与"XML 导入"的唯一实质差异。
    """
    day = start_date or datetime.now().strftime("%Y-%m-%d")

    def _hhmm(text: str) -> str:
        parts = str(text).strip().split(":")
        hh, mm = int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
        return f"{hh:02d}:{mm:02d}:00"

    if schedule == "minute":
        triggers = _MINUTE_TRIGGER.format(
            start=f"{day}T{_hhmm(time_str)}",
            end=f"{day}T{_hhmm(end_time)}",
            minutes=int(every_minutes),
        )
    elif schedule == "daily":
        triggers = _DAILY_TRIGGER.format(
            start=f"{day}T{_hhmm(time_str)}", interval=int(days_interval)
        )
    else:
        raise ValueError(f"未知 schedule={schedule!r}（可用 daily / minute）")

    workdir = ""
    if working_dir:
        workdir = f"\n      <WorkingDirectory>{_esc(str(working_dir))}</WorkingDirectory>"

    return _TASK_TEMPLATE.format(
        description=_esc(description or task_name),
        triggers=triggers,
        execution_limit=execution_limit,
        command=_esc(str(command)),
        arguments=_esc(str(arguments)),
        workdir=workdir,
    )


# ---------------------------------------------------------------------------
# 注册 / 删除 / 查询
# ---------------------------------------------------------------------------
def install_task(
    task_name: str,
    command: str,
    arguments: str = "",
    time_str: str = "17:30",
    *,
    description: str = "",
    working_dir: str = "",
    execution_limit: str = "PT3H",
    schedule: str = "daily",
    days_interval: int = 1,
    every_minutes: int = 10,
    end_time: str = "21:00",
    dry_run: bool = False,
) -> str:
    """注册/覆盖一个计划任务（XML 导入），返回可读回显。

    与旧的 ``schtasks /Create /SC DAILY /TR`` 相比，寄存器里显式写入：
    电池不停、非电池也启动、可用即补跑、3 小时上限、新实例忽略。
    注册后**自动回读**``<Arguments>``核对引号是否裸的（防多层转义静默降级）。
    """
    xml_text = build_task_xml(
        task_name,
        command,
        arguments,
        time_str,
        description=description,
        working_dir=working_dir,
        execution_limit=execution_limit,
        schedule=schedule,
        days_interval=days_interval,
        every_minutes=every_minutes,
        end_time=end_time,
    )

    if dry_run:
        return f"# dry-run：{task_name}\n{xml_text}"

    fd, tmp_s = tempfile.mkstemp(prefix="yq_task_", suffix=".xml")
    tmp = Path(tmp_s)
    try:
        with os.fdopen(fd, "w", encoding="utf-16") as f:
            f.write(xml_text)
        # ⚠️ 必须先关闭句柄再调 schtasks（2026-09-21 实测）：mkstemp 的 fd 若
        # 未关闭，schtasks 读 XML 时撞上「另一个程序正在使用此文件」rc=1 ——
        # 正是 PermissionError WinError 32 同源。fdopen 的 with 已确保关闭。
        cmd = f'schtasks /Create /F /TN "{task_name}" /XML "{tmp}"'
        rc, out = run_schtasks(cmd)
    finally:
        # 占用降级（Windows WinError 32）：杀毒/安全钩子（WorkBuddy sitecustomize
        # _safe_remove 等）可能短暂持有共享读句柄。注册结果是主线，删临时文件只是
        # 卫生动作 —— 失败只警告，不吞掉注册结果（与 os.replace 占用降级同型）。
        try:
            tmp.unlink(missing_ok=True)
        except PermissionError as e:
            print(f"[warn] 临时文件未能删除（占用，可忽略）: {tmp} ({e})")

    lines = [
        f"task: {task_name}",
        f"time: {time_str}（schedule={schedule}）",
        f"cmd : {cmd}",
        f"schtasks rc={rc}",
        out,
    ]

    info = query_task_xml(task_name)
    if info is None:
        lines.append("核对：注册后回读失败（任务可能不存在）")
        return "\n".join(lines)

    args_text = info.get("arguments", "")
    if '\\"' in args_text:
        lines.append(
            f"核对：[警告] <Arguments> 含转义引号 {args_text!r} —— "
            "运行时 Python 会收到带反斜杠的路径（见 fetch_altdata_daily._tr）"
        )
    else:
        lines.append(f"核对：Arguments = {args_text}  引号正常")

    lines.append(
        "条件：DisallowStartIfOnBatteries={} / StopIfGoingOnBatteries={} / "
        "StartWhenAvailable={} / ExecutionTimeLimit={}".format(
            info.get("disallow_start_if_on_batteries", "?"),
            info.get("stop_if_going_on_batteries", "?"),
            info.get("start_when_available", "?"),
            info.get("execution_time_limit", "?"),
        )
    )
    return "\n".join(lines)


def remove_task(task_name: str) -> str:
    """删除一个计划任务。"""
    cmd = f'schtasks /Delete /F /TN "{task_name}"'
    rc, out = run_schtasks(cmd)
    return f"cmd: {cmd}\nrc={rc}\n{out}"


def install_from_registry(key: str, *, time_str: str | None = None,
                          dry_run: bool = False) -> str:
    """按 ``config/schedule.yaml`` 的登记项重注册（注册单点 = 登记表）。

    各脚本自己的 ``--install-task`` 一律转调本函数，杜绝"登记表改了、脚本里那份
    硬编码没改"⇒ 重注册把任务静默切回旧口径（本项目历史最贵的一类事故）。
    """
    by_key = {t.get("key"): t for t in load_schedule()}
    t = by_key.get(key)
    if t is None:
        raise KeyError(f"登记表里没有 key={key}；可用：{sorted(k for k in by_key if k)}")
    return install_task(
        t["name"],
        t["command"],
        t.get("arguments", ""),
        time_str or t.get("time", "17:30"),
        description=t.get("description", ""),
        working_dir=t.get("working_dir", ""),
        execution_limit=t.get("execution_limit", "PT3H"),
        schedule=t.get("schedule", "daily"),
        days_interval=int(t.get("days_interval", 1)),
        every_minutes=int(t.get("every_minutes", 10)),
        end_time=t.get("end_time", "21:00"),
        dry_run=dry_run,
    )


def query_task_xml(task_name: str) -> dict[str, str] | None:
    """回读任务 XML，返回关心的字段；任务不存在或解析失败返回 None。"""
    rc, out = run_schtasks(f'schtasks /Query /TN "{task_name}" /XML')
    if rc != 0 or "<Task" not in out:
        return None
    try:
        root = ET.fromstring(out)
    except ET.ParseError:
        return None

    def _text(tag: str) -> str:
        el = root.find(f".//{_XML_NS}{tag}")
        return (el.text or "").strip() if el is not None and el.text else ""

    return {
        "command": _text("Command"),
        "arguments": _text("Arguments"),
        "working_directory": _text("WorkingDirectory"),
        "start_boundary": _text("StartBoundary"),
        "days_interval": _text("DaysInterval"),
        "enabled": _text("Enabled"),
        "disallow_start_if_on_batteries": _text("DisallowStartIfOnBatteries"),
        "stop_if_going_on_batteries": _text("StopIfGoingOnBatteries"),
        "start_when_available": _text("StartWhenAvailable"),
        "execution_time_limit": _text("ExecutionTimeLimit"),
        "multiple_instances": _text("MultipleInstancesPolicy"),
    }


#: 表示「任务正在运行」的结果码：``0x41301`` = SCHED_S_TASK_RUNNING（267009）。
#: 任务在跑时 ``Last Result`` 就是它，属正常瞬态 —— doctor 不当坏码。
_RUNNING_RCS = ("267009", "0x41301")

#: ``LastTaskResult`` 常见坏码 → 人话。只用于显示，不参与判据。
_RC_HINTS = {
    "-1073741510": "0xC000013A 进程被强制结束",
    "3221225786": "0xC000013A 进程被强制结束",
    "-1073741515": "0xC0000135 DLL 缺失",
    "-1073741701": "0xC000007B 镜像格式错误",
    "-1073740791": "0xC0000409 栈溢出/被强杀",
}


def _rc_hint(rc: object) -> str:
    """把坏码翻成人话；不认识给空串（``rc=5`` → ``" (0xC0000409 ...)"``）。"""
    hint = _RC_HINTS.get(str(rc).strip())
    return f"（{hint}）" if hint else ""

_STATUS_KEYS = {
    "state": ("计划任务状态", "Status", "Scheduled Task State"),
    "last_run": ("上次运行时间", "Last Run Time"),
    "last_result": ("上次结果", "Last Result"),
    "next_run": ("下次运行时间", "Next Run Time"),
}


def task_runtime_status(task_name: str) -> dict[str, str]:
    """取任务运行态（状态 / 上次运行 / 上次结果 / 下次运行）。缺字段给 ``?``。"""
    rc, out = run_schtasks(f'schtasks /Query /TN "{task_name}" /FO LIST /V')
    if rc != 0:
        return {k: "?" for k in _STATUS_KEYS}
    raw: dict[str, str] = {}
    for line in out.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        raw[key.strip()] = val.strip()
    out_map: dict[str, str] = {}
    for key, candidates in _STATUS_KEYS.items():
        out_map[key] = next((raw[c] for c in candidates if c in raw), "?")
    return out_map


def list_project_tasks(prefix: str = TASK_PREFIX) -> list[str]:
    """列出系统里登记在册的 ``\\<prefix>*`` 任务名（去掉前导反斜杠）。"""
    rc, out = run_schtasks("schtasks /Query /FO CSV /NH")
    if rc != 0:
        return []
    names = []
    for line in out.splitlines():
        line = line.strip()
        if not line or not line.startswith('"'):
            continue
        name = line.split('","')[0].strip('"').lstrip("\\")
        if prefix.lower() in name.lower():
            names.append(name)
    return sorted(names)


# ---------------------------------------------------------------------------
# 登记表 + 体检
# ---------------------------------------------------------------------------
def load_schedule(path: Path | str | None = None) -> list[dict]:
    """读 ``config/schedule.yaml`` 的 ``tasks`` 列表。

    返回值中的 ``${VAR:默认值}`` 已展开（解释器 / 仓库根 / 数据根），默认值即
    本机当前取值 ⇒ 环境变量未设时结果与登记表字面量逐字相同（零漂移、无需重注册）；
    换机器时设 ``YQ_PYTHON`` / ``YQ_REPO`` / ``YQ_DATA_ROOT`` 即可，见本表头部说明。
    """
    import yaml

    p = Path(path) if path else SCHEDULE_PATH
    data = expand_env(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    tasks = data.get("tasks") or []
    if not isinstance(tasks, list):
        raise ValueError(f"{p} 的 tasks 必须是列表")
    return tasks


def _latest_product(pattern: str) -> tuple[str, datetime] | None:
    """取 glob 命中的最新文件。``pattern`` 可以是项目内相对路径或绝对路径。"""
    p = Path(pattern)
    pat = str(p) if p.is_absolute() else str(ROOT / pattern)
    hits = [Path(x) for x in _glob.glob(pat)]
    hits = [h for h in hits if h.is_file()]
    if not hits:
        return None
    newest = max(hits, key=lambda x: x.stat().st_mtime)
    return newest.name, datetime.fromtimestamp(newest.stat().st_mtime)


def _date_in_name(name: str) -> str | None:
    """从产物文件名里取 8 位日期（``ranking_20260918.csv`` → ``20260918``）。

    判产物新鲜度必须用**文件名里的日期**，不能用 mtime：产物常在被杀之后由
    人工/次日补跑生成（如 09-18 的榜在 09-19 18:19 落盘），mtime 会晚于交易日
    从而把"缺当天产物"漏判成正常。
    """
    m = re.search(r"(20\d{6})", name)
    return m.group(1) if m else None


def _latest_trading_day() -> int | None:
    try:
        import pandas as pd

        from config import Config

        root = Path(str(Config.cache()["root"]).replace("//", "/"))
        p = root / "calendar.parquet"
        if not p.exists():
            return None
        return int(pd.read_parquet(p)["date"].max())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 产物判据（可插拔）
# ---------------------------------------------------------------------------
#: ``config/schedule.yaml`` 的 ``product_check: <name>`` 注册表。
#:
#: 为什么要它：单个 ``product_glob`` 只能表达「最新一个文件的日期」。对**一次写多张
#: 表**的任务（``altdata_daily`` 一跑写 7 张）完全不够——最新那张新鲜就判通过，
#: 中途死了也看不出来。故允许登记命名判据，由函数逐项核对。
#:
#: 判据签名：``fn(latest_day: int | None) -> (problems, notes, summary)``；
#: ``summary`` 进体检表的「产物」列（如 ``alt 7/7 表 @20261028``）。
_PRODUCT_CHECKS: dict[str, Callable[[int | None], tuple[list[str], list[str], str]]] = {}


def _product_check(name: str):
    """把函数注册为 ``product_check: <name>`` 判据（装饰器）。"""

    def _deco(fn):
        _PRODUCT_CHECKS[name] = fn
        return fn

    return _deco


#: altdata 日更链的**末位表**。``fetch_altdata_daily.py`` 的 ``ALL_TABLES`` 顺序
#: 固定，链尾数据存在 ⇒ 整轮跑到底了；缺 ⇒ 中途死掉（news 按日分片缺片即当日没跑，
#: cls 2026-11-20 起按年分区，改看文件内 max(pub_time)）。
_ALT_TAIL_SHARDS = (("cls", "alt_cls"), ("news", "alt_news"))

#: altdata 里「每个交易日必有新数据」的表 ⇒ 直接判数据日期水位。
_ALT_DATE_TABLES = (
    ("cninfo_holder", "alt_cninfo_holder.parquet", "ann_date"),
    ("macro_calendar", "alt_macro_calendar.parquet", "date"),
)

#: altdata 的三张**快照表**：每天全量重拉 ⇒ 判 mtime（``ann_date`` 会长期不更新，
#: 用它判必误报——与 ``rebuild_panels`` 里刻意留空 ``product_glob`` 同源）。
_ALT_SNAPSHOT_TABLES = ("holder_control", "inner_trade", "mgmt_hold")


@_product_check("altdata_tables")
def _check_altdata_tables(latest_day: int | None) -> tuple[list[str], list[str], str]:
    """逐表核对另类数据覆盖，而不是只看 ``_alt_meta.json``。

    为什么必须逐表：``AltDataCache._save_meta()`` 是**逐表增量写**（"磁盘为底、内存
    为准合并"），前三张快照表一成功就刷新 ``_alt_meta.json`` 的 mtime。2026-10-28
    任务在 ``cninfo_holder`` 处被无线网卡掉线打断（``cninfo`` 纯 HTTP 抓巨潮），
    meta 却仍是新的 ⇒ doctor 报「OK」而实际缺 4 张表（cls/news 两片全无）。
    """
    import pandas as pd

    from config import Config

    problems: list[str] = []
    notes: list[str] = []
    root = Path(str(Config.cache()["root"]).replace("//", "/"))
    if latest_day is None:
        return problems, ["altdata: 取不到最近交易日，跳过逐表核对"], "未核对"
    target = str(latest_day)
    ok = total = 0

    for table, fname, col in _ALT_DATE_TABLES:
        total += 1
        p = root / fname
        if not p.exists():
            problems.append(f"altdata 表 {table} 缺文件 {fname}")
            continue
        s = pd.read_parquet(p, columns=[col])[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            day = s.max().strftime("%Y%m%d")
        else:
            day = str(int(pd.to_numeric(s, errors="coerce").max()))
        if day < target:
            problems.append(f"altdata 表 {table} 数据止于 {day} < 最近交易日 {target}")
        else:
            ok += 1

    for table, sub in _ALT_TAIL_SHARDS:
        total += 1
        d = root / sub
        shards = sorted(d.glob("*.parquet")) if d.is_dir() else []
        if not shards:
            problems.append(f"altdata 表 {table} 无任何分片（{sub}/ 为空）")
            continue
        newest = max(f.stem.split("_")[-1] for f in shards)
        if table == "cls":
            # 2026-11-20 起 alt_cls 改为**按年分区**（cls_2026.parquet），文件名不再是
            # 日期 ⇒ 增量日数改看当年文件里的 max(pub_time)；旧布局（8 位分片名）
            # 仍按文件名判定，两者取大。
            year_shards = [s for s in shards
                           if len(s.stem.split("_")[-1]) == 4]
            if year_shards:
                latest_year = max(s.stem.split("_")[-1] for s in year_shards)
                p = d / f"cls_{latest_year}.parquet"
                try:
                    last = pd.read_parquet(p, columns=["pub_time"])["pub_time"].max()
                    newest = max(newest, pd.Timestamp(last).strftime("%Y%m%d"))
                except Exception:  # noqa: BLE001 - 空文件/坏文件回退到文件名判定
                    pass
        if newest < target:
            problems.append(
                f"altdata 表 {table} 最新数据 {newest} < 最近交易日 {target}"
                "（缺片/本轮没跑到）"
            )
        else:
            ok += 1

    for table in _ALT_SNAPSHOT_TABLES:
        total += 1
        p = root / f"alt_{table}.parquet"
        if not p.exists():
            problems.append(f"altdata 表 {table} 缺文件 alt_{table}.parquet")
            continue
        mday = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y%m%d")
        if mday < target:
            problems.append(f"altdata 表 {table} 本轮未重拉（mtime {mday} < {target}）")
        else:
            ok += 1

    if problems:
        notes.append("altdata 缺口可用 `fetch_altdata_daily.py --tables <表>` 补；"
                     "**news 例外**：快照源无历史，丢了拿不回来（设计限制）")
    return problems, notes, f"alt {ok}/{total} 表 @{target}"


@_product_check("yqcore_live_holdings")
def _check_yqcore_live(latest_day: int | None) -> tuple[list[str], list[str], str]:
    """yqcore 纸面账户的水位判据：读 ``paper_run`` 产物顶层的 ``mark_date``。

    2026-12-05 起纸面账户 = 回测重放到最新日（``scripts/live/paper_run.py``），
    水位看 ``live/paper/paper_<tier>_<ds>.json``；旧 ``live/meta_*.json`` 仅作回落。

    为什么不用 ``product_glob``：``holdings_/meta_<ds>`` 的文件名是**信号日**
    （持仓期内不变，月首换仓才开新期），按文件名日期判「覆盖最近交易日」天天必
    误报；日更重估真正推进的水位是 meta 内容里的 ``mark_date``（= 本次重估所用
    最新收盘日，每次日更都会推进）。
    """
    import json

    problems: list[str] = []
    notes: list[str] = []
    if latest_day is None:
        return problems, ["yqcore_live: 取不到最近交易日，跳过重估水位核对"], "未核对"
    paper_root = ROOT / "reports" / "yqcore" / "live" / "paper"
    tier_dirs = (
        ("yqcore-focus-k8", paper_root),
        ("yqcore-focus-k15", paper_root / "yqcore-focus-k15"),
        ("yqcore-breadth", paper_root / "yqcore-breadth"),
    )
    ok_marks: list[str] = []
    for tier, tdir in tier_dirs:
        papers = sorted(tdir.glob(f"paper_{tier}_*.json"))
        if not papers:
            problems.append(
                f"yqcore_live[{tier}]: {tdir.relative_to(ROOT)} 缺 paper_{tier}_*.json"
                "（先跑 scripts.live.paper_run --tier all）"
            )
            continue
        latest = papers[-1]
        try:
            mark = str(json.loads(latest.read_text(encoding="utf-8")).get("mark_date", ""))
        except (OSError, ValueError) as e:
            problems.append(f"yqcore_live[{tier}]: {latest.name} 读不了 —— {type(e).__name__}: {e}")
            continue
        mark_ds = mark.replace("-", "")
        if not (mark_ds.isdigit() and len(mark_ds) == 8):
            problems.append(f"yqcore_live[{tier}]: {latest.name} 缺有效 mark_date（got {mark!r}）")
            continue
        if int(mark_ds) < latest_day:
            problems.append(
                f"yqcore_live[{tier}]: 重估止于 {mark_ds} < 最近交易日 {latest_day}"
            )
        else:
            ok_marks.append(mark_ds)
    min_mark = min(ok_marks) if ok_marks else "缺失"
    return problems, notes, f"live {len(ok_marks)}/{len(tier_dirs)} @{min_mark}"


@_product_check("etf_tables")
def _check_etf_tables(latest_day: int | None) -> tuple[list[str], list[str], str]:
    """ETF 日更（``update_etf.py``，17:05）的水位判据。

    ``daily_etf`` 走缓存 ``_meta.json`` 水位（read-through 增量拉取时会刷新）；
    ``fund_share`` / ``fund_iopv`` 是直写合并表（无水位登记），按 mtime 判
    「随最近交易日重拉过」——合并器有新行才落盘，非交易日 mtime 自然停在
    上一交易日，与 target（最近交易日）一致，不误报。
    """
    import json

    from config import Config

    problems: list[str] = []
    notes: list[str] = []
    if latest_day is None:
        return problems, ["etf: 取不到最近交易日，跳过水位核对"], "未核对"
    root = Path(str(Config.cache()["root"]).replace("//", "/"))
    target = str(latest_day)
    ok = 0
    try:
        raw_etf = json.loads((root / "_meta.json").read_text(encoding="utf-8")).get("daily_etf", "")
        if isinstance(raw_etf, dict):
            raw_etf = raw_etf.get("last_date", "")
        wm = str(raw_etf or "").replace("-", "").strip()
    except (OSError, ValueError):
        wm = ""
    if not (wm.isdigit() and len(wm) == 8) or int(wm) < latest_day:
        problems.append(f"etf 表 daily_etf 水位 {wm or '空'} < 最近交易日 {target}"
                        "（daily_close etf_daily 未更新？）")
    else:
        ok += 1
    for t in ("fund_share", "fund_iopv"):
        p = root / f"{t}.parquet"
        if not p.exists():
            problems.append(f"etf 表 {t} 缺文件 {t}.parquet")
            continue
        mday = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y%m%d")
        if mday < target:
            problems.append(f"etf 表 {t} 未随最新交易日重拉（mtime {mday} < {target}）")
        else:
            ok += 1
    if problems:
        notes.append("ETF 缺口补法：`python -m scripts.ingest.update_etf`（默认模式"
                     "含日线+复权+份额/IOPV）；份额/IOPV 重跑一次即重拉合并")
    return problems, notes, f"etf {ok}/3 表 @{target}"


@_product_check("cninfo_holder")
def _check_cninfo_holder(latest_day: int | None) -> tuple[list[str], list[str], str]:
    """``daily_close`` 实需的巨潮增减持表（``cninfo_holder``）水位判据。

    2026-12-07 起 ``daily_close`` 移除了 3 条主策略均未消费的其余 6 张另类表，仅日更
    ``cninfo_holder``（供 ``inc_pure`` 使用）。巨潮晚间公告常在 18:13 后或次晨入库，
    因此以「文件 mtime 覆盖最近交易日」判本轮拉取成功，并附加 ``ann_date`` 滞后 ≤7
    自然日守卫（捕获上游接口真断流，不因 T 日晚间尚未出公告误报）。
    """
    import pandas as pd

    from config import Config

    problems: list[str] = []
    notes: list[str] = []
    if latest_day is None:
        return problems, ["cninfo_holder: 取不到最近交易日，跳过水位核对"], "未核对"
    root = Path(str(Config.cache()["root"]).replace("//", "/"))
    target = str(latest_day)
    p = root / "alt_cninfo_holder.parquet"
    if not p.exists():
        problems.append("altdata 表 cninfo_holder 缺文件 alt_cninfo_holder.parquet")
        notes.append("补拉：`python -m scripts.pipelines.fetch_altdata_daily --tables cninfo_holder`")
        return problems, notes, "cninfo 缺失"

    mday = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y%m%d")
    if mday < target:
        problems.append(f"altdata 表 cninfo_holder 本轮未重拉（mtime {mday} < {target}）")

    s = pd.read_parquet(p, columns=["ann_date"])["ann_date"]
    if pd.api.types.is_datetime64_any_dtype(s):
        day = s.max().strftime("%Y%m%d")
    else:
        day = str(int(pd.to_numeric(s, errors="coerce").max()))
    lag_days = (datetime.strptime(target, "%Y%m%d") - datetime.strptime(day, "%Y%m%d")).days
    if lag_days > 7:
        problems.append(
            f"altdata 表 cninfo_holder 数据止于 {day}（落后最近交易日 {target} 达 {lag_days} 天）"
        )

    if problems:
        notes.append("补拉：`python -m scripts.pipelines.fetch_altdata_daily --tables cninfo_holder`")
    return problems, notes, f"cninfo @{day}"


@_product_check("daily_close_bundle")
def _check_daily_close_bundle(latest_day: int | None) -> tuple[list[str], list[str], str]:
    """统一盘后流水线（``daily_close``）的组合产物水位体检。"""
    problems: list[str] = []
    notes: list[str] = []
    parts: list[str] = []

    p1, n1, s1 = _check_etf_tables(latest_day)
    p2, n2, s2 = _check_cninfo_holder(latest_day)
    p3, n3, s3 = _check_yqcore_live(latest_day)
    problems.extend(p1 + p2 + p3)
    notes.extend(n1 + n2 + n3)
    parts.extend([s1, s2, s3])

    # 信号面板新鲜度（signal_daily 产物：p2_focus_a15 / p2_defv）
    import json
    from research.focus_portfolio import DEFAULT_PRED_DIR
    from research.signal_daily import PANELS as P2_PANELS, pred_dir_of

    sig_dir = pred_dir_of(DEFAULT_PRED_DIR)
    sig_ok = 0
    for skey in ("p2_focus_a15", "p2_defv"):
        sp = sig_dir / P2_PANELS[skey]
        if not sp.exists():
            problems.append(f"signal_daily: 缺失 {sp.name}")
            continue
        mday = datetime.fromtimestamp(sp.stat().st_mtime).strftime("%Y%m%d")
        if latest_day is not None and int(mday) < latest_day:
            problems.append(f"signal_daily: {sp.name} mtime {mday} < 最近交易日 {latest_day}")
        else:
            sig_ok += 1
    parts.append(f"sig {sig_ok}/2")

    # 双轨出榜产物新鲜度（alla_daily_defv + alla_daily_solo）
    rank_ok = 0
    rank_marks: list[str] = []
    for rdir in ("alla_daily_defv", "alla_daily_solo"):
        rank_files = sorted((ROOT / "reports" / rdir).glob("ranking_*.csv"))
        if not rank_files:
            problems.append(f"daily_rank: reports/{rdir}/ 缺少 ranking_*.csv")
            continue
        rds = rank_files[-1].stem.replace("ranking_", "")
        if latest_day is not None and rds.isdigit() and int(rds) < latest_day:
            problems.append(f"daily_rank[{rdir}]: 最新榜单 {rds} < 最近交易日 {latest_day}")
        else:
            rank_ok += 1
            rank_marks.append(rds)
    parts.append(f"rank {rank_ok}/2 @{min(rank_marks) if rank_marks else '缺失'}")

    # ETF 纸面账本新鲜度
    etf_papers = sorted((ROOT / "reports" / "etf_champ" / "live").glob("paper_etf_monthly_*.json"))
    if not etf_papers:
        problems.append("etf_live: reports/etf_champ/live/ 缺 paper_etf_monthly_*.json")
        parts.append("etf_live 缺失")
    else:
        try:
            emark = str(json.loads(etf_papers[-1].read_text(encoding="utf-8")).get("mark_date", "")).replace("-", "")
        except (OSError, ValueError):
            emark = ""
        if latest_day is not None and (not emark.isdigit() or int(emark) < latest_day):
            problems.append(f"etf_live: 重估止于 {emark or '空'} < 最近交易日 {latest_day}")
        parts.append(f"etf_live @{emark or '异常'}")

    # 前端控制台 JSON 存在性与新鲜度
    ov_p = ROOT / "reports" / "site" / "data" / "overview.json"
    if not ov_p.exists():
        problems.append("site_data: reports/site/data/overview.json 缺失")
    elif latest_day is not None:
        ov_day = datetime.fromtimestamp(ov_p.stat().st_mtime).strftime("%Y%m%d")
        if int(ov_day) < latest_day:
            problems.append(f"site_data: overview.json mtime {ov_day} < 最近交易日 {latest_day}")
    return problems, notes, " | ".join(parts)


def _norm_path(s: str | None) -> str:
    """路径归一化：斜杠统一 + 去首尾空白/尾分隔符 + 大小写折叠（Windows 不区分）。"""
    t = (s or "").strip().replace("/", "\\").casefold()
    return t.rstrip("\\") if t else ""


def _hhmm(boundary: str | None) -> str:
    """从 ``2026-10-10T17:30:00`` 取 ``17:30``（取不到给空串）。"""
    if boundary and "T" in boundary:
        return boundary.split("T", 1)[1][:5]
    return ""


def registry_drift(task: dict, info: dict) -> list[str]:
    """比对**登记表**与**系统里实际注册的**命令/参数/时间/工作目录，返回差异描述。

    🚨 为什么必须有：``config/schedule.yaml`` 是注册唯一真源，但任务里的**绝对路径与
    参数是注册时烧进 XML 的**。只改表不重注册 = 表与系统脱钩（历史事故同型：改了
    登记表、系统仍跑旧口径）⇒ 体检必须能抓出来。``query_task_xml`` 已回读这些字段，
    本函数只做比对（纯函数，便于单测）。

    只比较路径与参数，不比较大小写差异（Windows 路径不区分）；``arguments`` 若仅大小写
    不同不算漂移（避免路径大小写造成假报警）。
    """
    out: list[str] = []
    if not info:
        return out
    if _norm_path(info.get("command")) != _norm_path(task.get("command")):
        out.append(f"命令不一致（XML={info.get('command')!r} vs 表={task.get('command')!r}）")
    reg_args = (task.get("arguments") or "").strip()
    xml_args = (info.get("arguments") or "").strip()
    if xml_args != reg_args and xml_args.casefold() != reg_args.casefold():
        out.append(f"参数不一致（XML={xml_args!r} vs 表={reg_args!r}）")
    reg_time = str(task.get("time", "")).strip()
    xml_time = _hhmm(info.get("start_boundary"))
    if reg_time and xml_time and reg_time != xml_time:
        out.append(f"计划时间不一致（XML={xml_time} vs 表={reg_time}）")
    wd = _norm_path(info.get("working_directory"))
    if wd and wd != _norm_path(task.get("working_dir")):
        out.append(f"工作目录不一致（XML={info.get('working_directory')!r} "
                   f"vs 表={task.get('working_dir')!r}）")
    reg_limit = str(task.get("execution_limit", "")).strip()
    xml_limit = (info.get("execution_time_limit") or "").strip()
    if reg_limit and xml_limit and reg_limit != xml_limit:
        out.append(f"执行时长上限不一致（XML={xml_limit} vs 表={reg_limit}）")
    return out


def doctor(*, path: Path | str | None = None, verbose: bool = True) -> int:
    """调度体检。返回 0 = 无异常；1 = 有需要处理的项目。"""
    tasks = load_schedule(path)
    registered = set(list_project_tasks())
    latest_day = _latest_trading_day()
    declared = {t.get("name") for t in tasks if t.get("name")}
    problems: list[str] = []
    notes: list[str] = []
    rows: list[str] = []

    if verbose:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        day_txt = str(latest_day) if latest_day else "?"
        print(f"调度体检  {stamp}   最近交易日 {day_txt}")
        print("图例：[OK] 正常 / [!!] 需处理 / [~~] 无问题，但带陈旧信号"
              "（如被杀的 rc、产物已由补跑补齐）")
        print("-" * 96)

    for t in tasks:
        key = t.get("key", "?")
        name = t.get("name", "")
        system = t.get("system", "schtasks")
        status = t.get("status", "active")

        if system == "workbuddy":
            aid = t.get("automation_id", "?")
            rows.append(f"[--] {key:<20} WorkBuddy 自动化 {aid}（脚本无法枚举，需人工核对）")
            continue

        exists = name in registered
        if status == "planned":
            mark = "[--]" if not exists else "[!!]"
            note = "未启用（登记为 planned，属预期）" if not exists else "标为 planned 却已注册"
            if exists:
                problems.append(f"{key}: 标为 planned 但系统里已存在")
            rows.append(f"{mark} {key:<20} plan   {note}")
            continue

        if status == "retired":
            mark = "[--]" if not exists else "[!!]"
            note = "已退休" if not exists else "已退休但系统里仍存在"
            if exists:
                problems.append(f"{key}: 标为 retired 但仍注册着")
            rows.append(f"{mark} {key:<20} ret    {note}")
            continue

        if not exists:
            problems.append(f"{key}: 登记为 active 但系统里没有该任务")
            rows.append(f"[!!] {key:<20} ---    登记 active 但系统未注册")
            continue

        rt = task_runtime_status(name)
        info = query_task_xml(name) or {}
        rc_raw = rt.get("last_result", "?")
        state = rt.get("state", "?")
        # 0x41301 = SCHED_S_TASK_RUNNING（任务正在跑）。此刻 last_result 就是它，
        # 属正常瞬态，不能当坏码（否则每次恰逢在跑就误报）。
        running = rc_raw in _RUNNING_RCS or "运行" in state or "Running" in state
        bad_rc = rc_raw not in ("0", "?") and not running
        disabled = "已禁用" in state
        # 本任务自己的问题清单（最后并入 problems）。warn 只决定 ``[!!]`` 标记，
        # 不决定「是不是问题」——两者必须分开，否则会出现「标了 [!!] 却写全部正常」。
        mine: list[str] = []
        if disabled:
            mine.append(f"{key}: 任务是「已禁用」状态，登记表却记为 active")

        # 条件核对：电池两条必须是 false（2026-09-21 全灭事故的根因）
        cond_bad = (
            info.get("disallow_start_if_on_batteries") == "true"
            or info.get("stop_if_going_on_batteries") == "true"
        )
        if cond_bad:
            mine.append(f"{key}: 任务条件仍带电池限制（裸建遗留）")

        # 漂移核对：登记表 vs 系统里实际注册的命令/参数/时间/工作目录
        # （只改 config/schedule.yaml 不重注册 ⇒ 系统仍跑旧口径，必须抓出来）
        drift = registry_drift(t, info)
        for d in drift:
            mine.append(f"{key}: 与登记表脱钩 —— {d}；"
                        f"跑 `task_scheduler install {key}` 重注册")

        # 产物核对。两种判据：命名判据（product_check，多产物任务用）/ 单 glob。
        # prod_fresh：True=已覆盖最近交易日，False=没覆盖/缺产物，None=无从判定
        prod_txt = "-"
        prod_fresh: bool | None = None
        check_name = t.get("product_check")
        pat = t.get("product_glob")
        if check_name:
            fn = _PRODUCT_CHECKS.get(check_name)
            if fn is None:
                mine.append(f"{key}: 登记了未实现的 product_check={check_name!r}"
                            f"（可用：{sorted(_PRODUCT_CHECKS)}）")
                prod_txt = "判据未实现"
            else:
                try:
                    sub_problems, sub_notes, prod_txt = fn(latest_day)
                except Exception as e:  # 判据本身坏了不能连带 doctor 崩掉
                    mine.append(f"{key}: 产物判据 {check_name} 执行失败 —— "
                                f"{type(e).__name__}: {e}")
                    prod_txt = "判据异常"
                else:
                    notes.extend(sub_notes)
                    mine.extend(f"{key}: {x}" for x in sub_problems)
                    prod_fresh = not sub_problems
        elif pat:
            hit = _latest_product(pat)
            if hit is None:
                prod_txt = "无产物"
                prod_fresh = False
                mine.append(f"{key}: 产物 {pat} 一个都没有")
            else:
                fname, ts = hit
                prod_txt = f"{fname} @{ts:%m-%d %H:%M}"
                prod_fresh = True
                if latest_day:
                    day = _date_in_name(fname) or ts.strftime("%Y%m%d")
                    if day < str(latest_day):
                        prod_txt += f" (未覆盖 {latest_day})"
                        prod_fresh = False
                        mine.append(
                            f"{key}: 最新产物日期 {day} < 最近交易日 {latest_day}"
                        )

        # rc 非 0 但产物已覆盖最近交易日 ⇒ 属**历史残留**：任务被杀后由人工/次日补跑
        # 落盘，而补跑不会回写任务的 LastTaskResult。只标注不计问题，否则一次已被修复
        # 的事故会让 doctor 长期变红、把真告警稀释掉（同 rebuild_panels 留空 glob 的理由）。
        stale_rc = bad_rc and prod_fresh is True
        if bad_rc and not stale_rc:
            mine.append(f"{key}: 上次运行 rc={rc_raw}{_rc_hint(rc_raw)}，"
                        f"且产物未覆盖最近交易日")
        if stale_rc:
            prod_txt += "，rc 为历史残留"

        problems.extend(mine)
        warn = bool(mine)
        mark = "[!!]" if warn else ("[~~]" if stale_rc else "[OK]")
        rows.append(
            f"{mark} {key:<20} "
            f"{t.get('time', '?'):<6} {state:<6} rc={rc_raw:<12} {prod_txt}"
        )

    unexpected = sorted(registered - declared)
    for n in unexpected:
        problems.append(f"系统里存在未登记的 YuriQuant 任务：{n}")

    if verbose:
        for r in rows:
            print(r)
        print("-" * 96)
        if problems:
            print(f"发现 {len(problems)} 项需处理：")
            for p in problems:
                print(f"  - {p}")
        else:
            print("全部正常。")
        if notes:
            print("提示：")
            for n in notes:
                print(f"  - {n}")

    return 1 if problems else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _cli() -> int:
    ap = argparse.ArgumentParser(description="Windows 计划任务注册收口 + 调度体检")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="调度体检（登记↔系统漂移 / 结果码 / 产物新鲜度）")
    sub.add_parser("list", help="列出系统里的 YuriQuant 任务")

    p_show = sub.add_parser("show", help="打印登记项的 XML")
    p_show.add_argument("key")
    p_show.add_argument("--time", default=None, help="覆盖登记的时间，如 17:30")

    p_ins = sub.add_parser("install", help="按登记表重注册")
    p_ins.add_argument("key")
    p_ins.add_argument("--time", default=None, help="覆盖登记的时间，如 17:30")

    p_rm = sub.add_parser("remove", help="删除任务（登记 key 或任务名）")
    p_rm.add_argument("key")

    args = ap.parse_args()

    if args.cmd == "doctor":
        return doctor()
    if args.cmd == "list":
        for n in list_project_tasks():
            print(n)
        return 0

    tasks = load_schedule()
    by_key = {t.get("key"): t for t in tasks}

    if args.cmd == "show":
        t = by_key.get(args.key)
        if t is None:
            print(f"登记表里没有 key={args.key}；可用：{sorted(k for k in by_key if k)}")
            return 2
        print(build_task_xml(
            t["name"],
            t["command"],
            t.get("arguments", ""),
            args.time or t.get("time", "17:30"),
            description=t.get("description", ""),
            working_dir=t.get("working_dir", ""),
            execution_limit=t.get("execution_limit", "PT3H"),
            schedule=t.get("schedule", "daily"),
            days_interval=int(t.get("days_interval", 1)),
            every_minutes=int(t.get("every_minutes", 10)),
            end_time=t.get("end_time", "21:00"),
        ))
        return 0

    if args.cmd == "install":
        try:
            print(install_from_registry(args.key, time_str=args.time))
        except KeyError as e:
            print(e.args[0])
            return 2
        return 0

    if args.cmd == "remove":
        name = by_key.get(args.key, {}).get("name", args.key)
        print(remove_task(name))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
