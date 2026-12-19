"""从 V0.1 实测输出提取离线展示数据。保留 PNG 原始字节和逐像素实体编号。"""

import base64
import hashlib
import json
import re
import struct
import sys
from itertools import groupby, product
from pathlib import Path
from tempfile import NamedTemporaryFile


CAPTURES = re.compile(r'<script id="captures" type="application/json">(.*?)</script>', re.S)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _png(path, size=None):
    data = path.read_bytes()
    _check(data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24, f"不是 PNG 文件 {path}")
    if size:
        _check(struct.unpack_from(">II", data, 16) == size, f"图像尺寸与记录不一致 {path}")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _native(folder):
    channels = _read(folder / "channels.json")
    report = _read(folder / "report.json")
    draws = _read(folder / "draws.json")
    width, height = channels["width"], channels["height"]
    stats = report["draws"]
    names, gpu = draws["short_id_to_entity"], dict(draws["gpu"])
    _check(draws["telemetry"] == stats and len(gpu) == stats["visible"], "原生渲染统计不一致")
    images = {key: _png(folder / f"{key}.png", (width, height))
              for key in ("rgb", "normal", "depth", "albedo", "wireframe_bounds", "overdraw_lod")}

    # 原始 u32 按左上角起始、行优先、小端序排列。0 表示背景。
    raw = (folder / "entity_id.u32").read_bytes()
    _check(len(raw) == width * height * 4, "实体编号数量与画面尺寸不符")
    ids, entities = [], {}
    for (short_id,), run in groupby(struct.iter_unpack("<I", raw)):
        ids.extend((sum(1 for _ in run), short_id))
        key = str(short_id)
        if short_id and key not in entities:
            name = names[key]
            entities[key] = [name, gpu[name]]
    revision = report["revision"]
    _check(re.fullmatch(r"rev-[a-f0-9]+", revision), "无效的世界版本")
    source = folder / "provenance.json"
    if not source.is_file():
        source = folder / "build/revisions" / revision / "provenance.json"
    provenance = _read(source)
    _check(provenance["world_revision"] == revision, "来源索引的版本与原生帧不一致")
    layer = (folder.parent / "skyline/layers/base_city.vlayer").read_bytes()
    digest = hashlib.sha256(layer).hexdigest()
    lines = layer.decode("utf-8").splitlines()
    sources = {}
    for key, (entity, _) in entities.items():
        entry = provenance["entries"][entity]["position.x"]
        line = entry["start_line"]
        last = next((j for j in range(line, min(line+8,len(lines))) if lines[j].strip() == "}"), None)
        _check(entry["source_sha256"] == digest and entry["layer"] == "base_city"
               and lines[line - 3].strip() == f'entity "{entity}" {{'
               and lines[line - 1].strip().startswith("position ")
               and last is not None, f"实体定义与原生画面的来源不符 {entity}")
        sources[key] = [line, lines[line - 3:last + 1]]
    occlusion = stats.get("occlusion")
    _check(occlusion and occlusion["history_valid"] and not report["debug_messages"]
           and occlusion["submitted"] + occlusion["culled"] == stats["visible"], "缺少有效的遮挡复测")
    return dict(occlusion=occlusion, width=width, height=height, adapter=report["adapter"]["name"], sources=sources,
                revision=report["revision"], images=images, ids=ids, entities=entities,
                **{k: stats[k] for k in ("instances", "visible", "near", "triangles")})


def _bench(folder, adapter):
    rows = []
    for scene, height, cache in product(("high", "low"), (1080, 1440), ("cold", "warm")):
        case = f"{scene}-{height}p-{cache}"
        item = _read(folder / case / "report.json")
        _check((item["scenario"], item["height"], item["cache"]) == (scene, height, cache)
               and item["adapter"]["name"] == adapter, f"压测场景或显卡不一致 {case}")
        stats = item["stats"]
        rows.append(dict(scenario=scene, height=height, cache=cache,
                         missing=stats["missing_frames"], slow=stats["slow_frames"],
                         **{k: stats["frame_ms"][k] for k in ("p50", "p95", "p99")}))
    return rows


def _edit(folder):
    summary = _read(folder / "m5-summary.json")
    _check(summary["verdict"] == "PASS" and summary["driver"] == "agent_callback"
           and len(summary["snapshots"]) == 4, "缺少完整的 Agent 回归证据")
    frames = []
    for stage, record in zip(("base", "layout", "repair", "full"), summary["snapshots"]):
        data = _read(folder / f"{stage}.json")
        view, pick, build = data["view"], data["pick"], data["build"]
        sid, vid = data["snapshot_id"], view["view_id"]
        _check(Path(sid).name == sid and sid.startswith("snap-") and
               Path(vid).name == vid and vid.startswith("view-"), "快照编号或视图编号无效")
        _check(sid == record["snapshot_id"] == view["snapshot_id"] == pick["snapshot_id"]
               and vid == pick["view_id"] and record["logic"] == data["logic_hash"]
               and record["revision"] == build["world_revision"], f"快照与回归摘要不一致 {stage}")
        source = folder / "snapshots" / sid / "views" / vid
        width, height = view["width"], view["height"]
        x, y = pick["x"], pick["y"]
        ids = (source / "entity_id.u32").read_bytes()
        _check(0 <= x < width and 0 <= y < height and len(ids) == width * height * 4,
               f"拾取像素越界或缺少实体编号 {stage}")
        short_id, = struct.unpack_from("<I", ids, (y * width + x) * 4)
        _check(short_id == pick["short_id"] and view["short_id_to_entity"][str(short_id)]
               == pick["entity_id"] == "city_A" and pick["field_path"] == "position.x",
               f"拾取像素与目标不一致 {stage}")
        hits = data["overlap"]["hits"]
        overlap = hits[0]["overlap_extents"]["x"] if hits else None
        _check(data["overlap"]["complete"] and overlap == record["overlap"]
               and record["sun"] == data["sun_angle_deg"]
               and record["pick"]["effective_value"] == pick["effective_value"],
               f"编辑结果与回归摘要不一致 {stage}")
        provenance = pick["provenance"]
        frames.append(dict(rgb=_png(source / "rgb.png", (width, height)),
                           wire=_png(source / "wireframe_bounds.png", (width, height)),
                           x=pick["effective_value"], pixel=[x, y], line=provenance["start_line"],
                           layer=provenance["layer"], sun=record["sun"], overlap=overlap,
                           revision=record["revision"], logic=record["logic"],
                           chunks=len(build["updated_chunks"]), snapshot=sid))
    return frames


def build(folder):
    """返回可直接序列化为 JSON 的精选数据，不带机器路径和临时目录。"""
    phases = ("M2","M3","M4","M5")
    suite = _read(folder / "suite/results.json")
    for phase in phases:
        origin = _read(folder / phase / "origin.json")
        _check(origin["source_sha256"] == suite["source_sha256"] and origin["unchanged"],
               f"{phase} 证据来自另一个源码版本")
    m4, m5 = (folder / phase / "evidence" for phase in ("M4","M5"))
    native = _native(folder / "inspection")
    looks = {}
    for key in ("avenue", "daybreak", "center", "panorama"):
        source = folder / "gallery" / key
        report = _read(source / "report.json")
        _check(report["appearance"]["physical_sky"] and report["appearance"]["shadows"]
               and not report["debug_messages"] and report["revision"] == native["revision"]
               and report["adapter"]["name"] == native["adapter"], f"光照样例与场景不符 {key}")
        looks[key] = dict(rgb=_png(source / "rgb.png"), sun=report["sun"],
                          height=report["camera"]["position"]["y"], visible=report["draws"]["visible"])
    capture = _read(folder / "viewport/check.json")
    replay = _read(folder / "viewport/play.json")
    _check(all(capture[key] == replay[key] for key in ("frames", "tick", "sizes", "channels")),
           "窗口录制与回放的帧数、时刻、窗口尺寸或通道不一致")
    city = dict(frames=capture["frames"], sizes=capture["sizes"],
                samePose=capture["pose"] == replay["pose"])
    verified = {}
    for phase in phases:
        source = folder / phase / "evidence"
        result = _read(source / "verified.json")
        _check(result["milestone"] == phase, f"验证记录与里程碑不一致 {phase}")
        verified[phase] = result["summary"]
    _check(city["samePose"] and len(capture["channels"]) == 7 and
           len(city["sizes"]) >= 2 and not capture["debug_messages"] and not replay["debug_messages"],
           "视口检查未通过")
    return dict(native=native, city=city, looks=looks, hud=_png(folder / "viewport/viewport.png"),
                street=_png(m4 / "low-1080p-warm/diagnostic/rgb.png", (1920, 1080)),
                bench=_bench(m4, native["adapter"]), edit=_edit(m5), verified=verified)


def refresh(folder, html_path):
    """仅当实测输出齐全且有变化时替换内置快照，返回是否已写入。"""
    html = html_path.read_bytes().decode("utf-8")
    block = CAPTURES.search(html)
    _check(block and not CAPTURES.search(html, block.end()), "成果页须包含唯一的 captures 数据块")
    try:
        captures = build(folder)
    except FileNotFoundError as exc:
        print(f"缺少实测文件 {Path(exc.filename).name}，保留已有成果快照。", file=sys.stderr)
        return False
    payload = json.dumps(captures, ensure_ascii=False, separators=(",", ":"),
                         allow_nan=False).replace("<", "\\u003c")
    if block[1].strip() == payload:
        return False
    updated = html[:block.start(1)] + "\n" + payload + "\n" + html[block.end(1):]
    output = NamedTemporaryFile(dir=html_path.parent, delete=False)
    temp = Path(output.name)
    try:
        with output:
            output.write(updated.encode("utf-8"))
        temp.chmod(html_path.stat().st_mode)
        temp.replace(html_path)
    finally:
        temp.unlink(missing_ok=True)
    return True


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    refresh(here.parents[1] / "artifacts/v01", here / "showcase.html")
