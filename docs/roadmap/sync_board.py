"""从仓库根目录运行 python docs/roadmap/sync_board.py 刷新看板，--stdout 仅输出 JSON。

核对工作区实跑记录、源码摘要、独立里程碑报告和目标测试。刷新本身不运行引擎。
artifacts 未纳入 Git，缺少记录时沿用同一任务在 HTML 中保存的进度依据。
"""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BOARD = HERE / "index.html"
CHECKLIST = HERE / "开发清单.md"
ARTIFACTS = ROOT / "artifacts/v01"
PLAN = ARTIFACTS / "task_plan.md"
DATA = re.compile(r'<script id="project-data" type="application/json">(.*?)</script>', re.S)
HEADING = re.compile(r"##\s+(\d+)\s+(M\d+)\s*·\s*(.+?)\s+(\S+)\s*")
GROUP = re.compile(r"^- \[([ xX])\]\s+#?(\d+)(?:\s*[-–—~至]\s*#?(\d+))?\s+(.+)$", re.M)
TEST = re.compile(r"(?m)^\s*#\[test\]\s*(?:#\[[^\n]*\]\s*)*fn\s+(m\d+_\w+)\s*\(")
COMMON = (
    "本项须接入实际代码并新增指定名称的普通 Rust #[test]。保留所有旧接口和测试，"
    "禁止隐藏、禁用、改写旧断言、硬编码结果或伪造设备与性能数据。无法实测须明确报告。"
)


def relative(path):
    return path.relative_to(ROOT).as_posix()


def checklist():
    sections = re.split(r"(?m)(?=^##\s+\d+)", CHECKLIST.read_text(encoding="utf-8-sig"))
    seen = set()
    for section in sections[1:]:
        heading, _, body = section.partition("\n")
        match = HEADING.fullmatch(heading)
        if not match or int(match[1]) in seen:
            raise ValueError(f"任务标题「{heading}」格式异常或编号重复")
        number, phase, title, handoff = match.groups()
        seen.add(int(number))
        description, _, targets = body.partition("目标测试名为")
        tests = re.findall(r"`(\w+)`", targets)
        if not tests:
            raise ValueError(f"任务 {number} 缺少目标测试名")
        yield dict(id=int(number), phase=phase, title=title, tests=tests,
                   details=description.strip().removesuffix(COMMON).strip()), handoff
    if not seen:
        raise ValueError("未解析到任务，已取消刷新")


def run_evidence():
    result = ARTIFACTS / "suite/results.json"
    if not result.is_file():
        return None
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "tools"))
    from verify_workspace import source_digest
    tested = json.loads(result.read_text(encoding="utf-8"))
    digest = source_digest()
    if tested["source_sha256"] != digest:
        return set(), {}
    names = {key.split("::")[-1] for key in tested["workspace"]}
    reports = {}
    for phase in ("M2", "M3", "M4", "M5"):
        directory = ARTIFACTS / phase
        path = directory / "evidence/verified.json"
        provenance = directory / "origin.json"
        if not path.is_file() or not provenance.is_file():
            continue
        gate = json.loads(path.read_text(encoding="utf-8-sig"))
        origin = json.loads(provenance.read_text(encoding="utf-8-sig"))
        if (origin.get("source_sha256") == digest and origin.get("unchanged") and
                gate["milestone"] == phase and gate.get("summary") and
                (phase != "M5" or gate.get("agent_callback") is True)):
            reports[phase] = gate["summary"], relative(path)
    return names, reports


def progress(task, handoff, group, old, locations, evidence):
    checked, label = group or (False, "")
    phase, tests, found = task["phase"], task["tests"], task["found"]
    same = old and all(task[k] == old.get(k) for k in ("phase", "title", "tests"))
    if evidence is not None:
        names, reports = evidence
        task["passed"] = [t for t in found if t in names]
        if task["passed"] != tests:
            return "review", "当前源码缺少本项全部测试通过的记录。", "artifacts/v01/suite/results.json"
        if phase in reports:
            summary, path = reports[phase]
            return "done", summary, path
        return "review", "本项目标测试已通过，等待同一版本的独立里程碑报告。", "artifacts/v01/suite/results.json"
    if same and not PLAN.exists() and old.get("passed") == tests and found == tests:
        task["passed"] = old["passed"]
        return old["status"], old["evidence"], old["path"]
    if checked:
        return "review", "开发计划已勾选此项，等待核对独立测试记录。", relative(PLAN)
    if group is None and same and old["status"] != "todo":
        return old["status"], old["evidence"], old["path"]
    if found == tests and "复查" in label:
        return "review", "已找到全部目标测试，开发计划要求复查已有修复和兼容性。", relative(PLAN)
    if handoff in {"增量已通过", "已完成", "已通过", "待整体验收", "进行中"}:
        status = {"待整体验收": "review", "进行中": "doing"}.get(handoff, "done")
        return status, f"开发清单的交接状态为「{handoff}」。", relative(CHECKLIST)
    if found:
        text = f"已找到 {len(found)} 个目标测试，仍需核对实现和运行结果。"
        return "doing", text, relative(locations[found[0]])
    return "todo", "清单中尚未交付，工作树内未找到目标测试。", relative(CHECKLIST)


def snapshot(previous):
    plan = {}
    if PLAN.is_file():
        for mark, start, end, label in GROUP.findall(PLAN.read_text(encoding="utf-8-sig")):
            for number in range(int(start), int(end or start) + 1):
                plan[number] = (mark.lower() == "x", label)
    locations = {}
    for path in sorted((ROOT / "crates").rglob("*.rs")):
        for test in TEST.findall(path.read_text(encoding="utf-8-sig")):
            locations[test] = path
    evidence = run_evidence()
    baseline = {item["id"]: item for item in previous.get("tasks", [])}
    tasks = []
    for task, handoff in checklist():
        key = task["id"]
        task["found"] = [t for t in task["tests"] if t in locations]
        task["status"], task["evidence"], task["path"] = progress(
            task, handoff, plan.get(key), baseline.get(key), locations, evidence
        )
        tasks.append(task)
    if tasks == previous.get("tasks") and previous.get("updated"):
        return previous
    return {"updated": datetime.now().strftime("%Y-%m-%d %H:%M"), "tasks": tasks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdout", action="store_true", help="仅输出 UTF-8 JSON")
    args = parser.parse_args()
    html = BOARD.read_bytes().decode("utf-8") if BOARD.exists() else ""
    block = DATA.search(html)
    if not args.stdout and (not block or DATA.search(html, block.end())):
        raise ValueError("index.html 必须包含且仅包含一个 project-data 数据块")
    previous = json.loads(block[1]) if block and block[1].strip() else {}
    current = snapshot(previous)
    payload = json.dumps(current, ensure_ascii=False, indent=2).replace("<", "\\u003c")
    if args.stdout:
        sys.stdout.buffer.write((payload + "\n").encode("utf-8"))
        return
    if previous == current and "<" not in block[1]:
        return
    updated = html[:block.start(1)] + "\n" + payload + "\n" + html[block.end(1):]
    output = NamedTemporaryFile(dir=HERE, delete=False)
    temp = Path(output.name)
    try:
        with output:
            output.write(updated.encode("utf-8"))
        temp.chmod(BOARD.stat().st_mode)
        temp.replace(BOARD)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
