"""Black-box milestone checks. Only the child processes see the transient build environment."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import tempfile
import threading
import time
import zlib


def _require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _number(value, label, minimum=0, integer=False):
    valid = type(value) is int or (not integer and type(value) is float and math.isfinite(value))
    _require(valid and value >= minimum, f"{label} 应为不小于 {minimum} 的有效数值，实际 {value!r}")
    return value


def _path(folder, name, limit=128 << 20):
    """Reject links, path escapes and oversized evidence before reading it."""
    base = folder.resolve(strict=True)
    path = Path(name)
    if not path.is_absolute():
        path = base / path
    _require(path.is_relative_to(base) and ".." not in path.parts, f"证据路径超出目录 {name}")
    for ancestor in [path, *path.parents]:
        if ancestor == base:
            break
        info = ancestor.lstat()
        _require(not stat.S_ISLNK(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 1024,
                 f"证据不允许链接 {ancestor.name}")
    info = path.stat()
    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and 0 < info.st_size <= limit,
             f"缺失、非独占、空或超出大小限制的证据 {path.name}")
    return path


def _save(file, value):
    file.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _json(folder, name="report.json"):
    return json.loads(_path(folder, name).read_text(encoding="utf-8-sig"))


def _rows(folder, name):
    with _path(folder, name).open(encoding="utf-8-sig") as file:
        for n, line in enumerate(file, 1):
            row = json.loads(line)
            _require(isinstance(row, dict), f"{name} 第 {n} 行不是记录对象")
            yield row


def _coord(value):
    _require(isinstance(value, list) and len(value) == 2 and
             all(type(i) is int for i in value), f"无效区块坐标 {value!r}")
    return tuple(value)


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-fA-F]{64}", value)


class _Gate:
    def __init__(self, root, folder, target):
        self.root, self.folder = root, folder
        self.env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_TERM_COLOR="never")
        self.bin = target / "release"
        self.suffix = ".exe" if os.name == "nt" else ""
        self.env["VECTIS_WORKER_EXE"] = str(self.bin / ("vectis-worker" + self.suffix))
        self.cmd("build", ["cargo", "build", "--offline", "--release", "--locked",
                           "--workspace", "--bins"], timeout=1800)

    def cmd(self, name, args, *, extra=None, timeout=600):
        log = self.folder / (name + ".log")
        with log.open("xb") as output:
            try:
                proc = subprocess.run([str(x) for x in args], cwd=self.root, env={**self.env, **(extra or {})},
                                      stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"{name} 超过 {timeout} 秒，请查 {log.name}") from exc
        if proc.returncode:
            with log.open("rb") as file:
                file.seek(max(0, log.stat().st_size - 1600))
                detail = file.read(1600).decode("utf-8", "replace")
            raise RuntimeError(f"{name} 退出码 {proc.returncode}，详见 {log.name}\n{detail}")

    def cli(self, name, *args):
        self.cmd(name, [self.bin / ("vectis" + self.suffix), *args])

    def city(self, name, count):
        out = self.folder / name
        self.cli(name, "city", "generate", "--out", out, "--instances", count)
        meta = _json(out)
        _require(meta["instances"] == count and meta["chunks"] == 64, f"{name} 未生成 8×8、{count} 实例")
        world = _path(out, "world.vworld")
        layer = _path(out, "layers/base_city.vlayer").read_text(encoding="utf-8-sig")
        ids = re.findall(r'(?:^|[;\n])\s*entity\s+"([^"\n]+)"', layer)
        assets = re.findall(r'(?:^|[;\n{])\s*asset\s+"([^"\n]+\.gltf)"', layer)
        refs = set(assets)
        _require(len(ids) == len(set(ids)) == count and {"city_A", "city_B"} <= set(ids),
                 "base_city.vlayer 须含指定数量的唯一 KDL 实体及 city_A、city_B")
        _require(refs and len(assets) == count,
                 "每个实际实体须引用 .gltf，不接受盒体代理或仅有统计数")
        texture = _path(out, meta["texture"])
        _require(texture.suffix.lower() == ".png", "生成器的 texture 必须是可替换的外部 PNG")
        images, geometry = set(), set()
        for name in refs:
            asset = _path(out, name)
            data = _json(out, name)
            _require(data["asset"]["version"] == "2.0" and data["meshes"], "缺少 glTF 2.0 网格")
            for buf in data["buffers"]:
                bufpath = _path(out, os.path.normpath(asset.parent / buf["uri"]))
                _require(bufpath.suffix.lower() == ".bin" and bufpath.stat().st_size >= buf["byteLength"] > 0,
                         f"无效 glTF 外部缓冲区 {bufpath.name}")
                geometry.add(hashlib.sha256(bufpath.read_bytes()).digest())
            for image in data.get("images", []):
                images.add(_path(out, os.path.normpath(asset.parent / image["uri"])))
        _require(texture in images and len(images) >= 64 and geometry,
                 "需每块独占的外部贴图，且待修改 PNG 必须被 glTF 引用")
        return world, texture

    def adapters(self):
        self.cli("adapters", "--list-adapters", "--json", "--probe")
        return _json(self.folder, "adapters.log")["adapters"]


def _check_png(path, width, height):
    raw = path.read_bytes()
    _require(raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR" and
             raw[16:24] == struct.pack(">II", width, height), f"{path.name} 不是指定尺寸的 PNG")
    pos = 8
    compressed = bytearray()
    while pos + 12 <= len(raw):
        n = int.from_bytes(raw[pos:pos+4], "big")
        tag, data = raw[pos+4:pos+8], raw[pos+8:pos+8+n]
        _require(len(data) == n and zlib.crc32(tag + data) == int.from_bytes(raw[pos+8+n:pos+12+n], "big"),
                 f"{path.name} 图像块损坏")
        pos += 12 + n
        if tag == b"IDAT":
            compressed.extend(data)
        if tag == b"IEND":
            break
    inflate = zlib.decompressobj()
    pixels = inflate.decompress(compressed, min(128 << 20, height * (8 * width + 1)) + 1)
    _require(pos == len(raw) and raw[-8:-4] == b"IEND" and inflate.eof and len(pixels) >= height,
             f"{path.name} 图像数据为空或不完整")
    return hashlib.sha256(pixels).hexdigest()


def _check_id(folder, view, x, y, expected):
    width, height = view["width"], view["height"]
    _require(type(x) is int and type(y) is int and 0 <= x < width and 0 <= y < height,
             f"拾取坐标越界 ({x},{y})")
    raw = _path(folder, view["channels"]["entity_id"])
    _require(raw.stat().st_size == width * height * 4, "entity_id 应为紧排的小端 32 位整数")
    with raw.open("rb") as file:
        file.seek((y * width + x) * 4)
        number = int.from_bytes(file.read(4), "little")
    entity = view["short_id_to_entity"][str(number)] if number else None
    _require(entity == expected, f"像素 ({x},{y}) 的真实 ID 为 {entity}，期望 {expected}")


def _events(folder, start, gpu=False, textures=None):
    """Find a real read → commit → eviction → reread cycle for one start-cell texture."""
    states, committed, evicted = {}, False, False
    for row in _rows(folder, "events.jsonl"):
        _number(row["tick"], "事件 tick", integer=True)
        if _coord(row["chunk"]) != start:
            continue
        op = row["op"]
        if op == "commit":
            if evicted:
                for s in states.values():
                    if ("reupload" if gpu else "reread") in s:
                        s.add("recommit")
            committed = True
        if op == "evict" and committed:
            evicted = True
        if op not in ("read", "upload", "release"):
            continue
        asset = row.get("asset")
        if not _sha(asset) or (textures is not None and asset not in textures):
            continue
        s = states.setdefault(asset, set())
        if op == "release":
            if "upload" in s:
                s.add("release")
        elif _number(row["bytes"], op + " 字节", integer=True) > 0:
            if not evicted:
                if op == "read" or "read" in s:
                    s.add(op)
            elif op == "read" and "read" in s:
                s.add("reread")
            elif op == "upload" and {"release", "reread"} <= s:
                s.add("reupload")
    needed = {"read", "reread", "recommit"}
    if gpu:
        needed.update(("upload", "release", "reupload"))
    _require(any(needed <= state for state in states.values()),
             f"起点 {start} 未见同一纹理驱逐再载的实际证据，需要 {sorted(needed)}")


def _m2(g):
    world, texture = g.city("city", 1024)
    reports = []
    for name in ("before", "after"):
        out = g.folder / name
        g.cli(name, "city", "stream", "--world", world, "--out", out, "--build-dir", g.folder / "cache",
              "--ticks", 1000)
        r = _json(out)
        _require(r["chunks"] == 64 and r["instances"] == 1024 and r["revision"], "流式加载未覆盖指定城市")
        for field in ("mesh_hashes", "texture_hashes"):
            hashes = r[field]
            _require(hashes and len(hashes) == len(set(hashes)) and all(map(_sha, hashes)), field + " 内容标识无效")
        _require(len(r["mesh_hashes"]) >= 2 and len(r["texture_hashes"]) >= 64, "几何或区块独占贴图不足")
        first, second = [[_coord(c) for c in order] for order in r["read_orders"]]
        _require(first != second and len(set(first)) >= 2 and set(first) == set(second),
                 "两轮 replay 的实际读完顺序应不同且覆盖相同区块")
        _require(0 <= r["cpu_final"] <= r["cpu_peak"] <= r["cpu_budget"] and r["cpu_peak"] > 0, "CPU 驻留预算异常")
        rows = list(_rows(out, "hashes.jsonl"))
        _require(len(rows) == 1000, f"{name} 只见 {len(rows)} 步，应为 1000")
        for tick, row in enumerate(rows, 1):
            _require(row["tick"] == tick and _sha(row["first"]) and _sha(row["bench"]) and
                     row["first"] == row["second"] and row["bench"] == row["replay"],
                     f"{name} 在第 {tick} 步逻辑哈希或提交顺序不符")
        _require(all(len({row[k] for row in rows}) == 1000 for k in ("first", "bench")),
                 "逻辑哈希未涵盖 tick 或使用了重复样本")
        _events(out, _coord(r["start"]), textures=set(r["texture_hashes"]))
        reports.append(r)
        if name == "before":
            # Change actual pixels of one generated external PNG, never a repository asset.
            def block(tag, data):
                return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
            header = struct.pack(">IIBBBBB", 2, 2, 8, 6, 0, 0, 0)
            color = hashlib.sha256(texture.read_bytes()).digest()
            pixels = b"\x00" + color[:3] + b"\xff" + color[3:6] + b"\xff"
            texture.write_bytes(b"\x89PNG\r\n\x1a\n" + block(b"IHDR", header)
                                + block(b"IDAT", zlib.compress(pixels * 2)) + block(b"IEND", b""))
    a, b = reports
    _require(a["revision"] != b["revision"] and set(a["texture_hashes"]) != set(b["texture_hashes"]),
             "替换实际外部 PNG 后，版本和纹理身份必须更新")
    _require(set(a["mesh_hashes"]) == set(b["mesh_hashes"]) and a["mesh_writes"] > 0 and b["mesh_writes"] == 0,
             "纹理变更不应重新写入几何")
    return "M2 通过。两次烘焙各完成 1000 步，扰动读盘与提交日志回放一致，起点回载和纹理独立更新已核对。"


def _m3(g):
    world, _ = g.city("city", 256)
    out = g.folder / "gpu"
    g.cli("gpu", "city", "verify-gpu", "--world", world, "--out", out, "--adapter", "warp")
    r = _json(out)
    adapter = r["adapter"]
    _require(adapter["is_warp_entry"] and adapter["is_software"] and
             any(a["luid"] == adapter["luid"] and a["is_warp_entry"] for a in g.adapters()), "未实际使用 WARP")
    _require(r["debug_messages"] == [] and r["snapshot_id"], "存在未处理的 DX12 诊断或缺少快照")
    fence = r["fence"]
    _require(0 <= fence["held"] < fence["submitted"] <= fence["completed"] and fence["reclaimed_bytes"] > 0,
             "缺少受控延迟、完成及资源回收的 Fence 记录")
    ids, picked, images = set(), set(), set()
    for view in r["views"]:
        ids.add(view["view_id"])
        w = _number(view["width"], "width", 1, True)
        h = _number(view["height"], "height", 1, True)
        for field in ("cpu", "gpu"):
            items = view[field]
            _require(items and len({item[0] for item in items}) == len(items), f"{field} 可见列表为空或有重复")
            for name, lod in items:
                _require(isinstance(name, str) and name, "无持久实体编号")
                _number(lod, "LOD", integer=True)
        _require(sorted(view["cpu"]) == sorted(view["gpu"]), f"{view['view_id']} 的 GPU 可见集或 LOD 与 CPU 不一致")
        for channel in ("rgb", "normal", "depth", "albedo", "wireframe_bounds", "overdraw_lod"):
            digest = _check_png(_path(out, view["channels"][channel]), w, h)
            if channel == "rgb":
                images.add(digest)
        pick = view["pick"]
        entity = pick["entity_id"]
        _require(entity in {item[0] for item in view["gpu"]}, "拾取目标没有通过 GPU 剔除")
        _check_id(out, view, pick["x"], pick["y"], entity)
        picked.add(entity)
    _require(len(ids) == len(r["views"]) >= 2 and len(images) >= 2 and len(picked) == 1,
             "需要同一快照的不同画面及唯一机位编号，且能拾取同一实体")
    return f"M3 通过。WARP 的 {len(ids)} 个机位已核对七个通道、GPU 与 CPU 可见集、像素拾取和 Fence 回收。"


def _hardware_5080(g):
    """Independently confirm a local device, then select a current DXGI LUID."""
    _require(os.name == "nt", "M4 需在 Windows 原生 DX12 与真实 RTX 5080 环境运行")
    system = Path(os.environ["SystemRoot"]) / "System32"
    query = system / "nvidia-smi.exe"
    if query.is_file():
        args = [query, "--query-gpu=name,driver_version", "--format=csv,noheader"]
    else:
        args = [system / "WindowsPowerShell/v1.0/powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                "Get-CimInstance -ClassName Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json"]
    g.cmd("hardware", args, timeout=45)
    marker = re.compile(r"\bRTX\s+5080\b", re.I)
    _require(marker.search(_path(g.folder, "hardware.log").read_text(encoding="utf-8", errors="replace")),
             "系统未确认真实 RTX 5080，拒绝用其他显卡或 WARP 代替性能验收")
    for adapter in g.adapters():
        caps = adapter.get("capabilities") or {}
        if (adapter["vendor_id"] == 0x10DE and marker.search(adapter["name"]) and
                not adapter["is_software"] and not adapter["is_warp_entry"] and caps.get("device_created") and
                caps.get("supports_sm_6_6") and caps.get("supports_binding_tier_3") and
                caps.get("supports_bindless_compute_probe")):
            return adapter
    raise RuntimeError("未找到经过探测的 RTX 5080 DXGI 适配器，请检查 --list-adapters --probe 的输出")


def _frames(out, r, low):
    rows = list(_rows(out, "frames.jsonl"))
    _require(len(rows) >= 120, "压测每组至少记录 120 个实测帧")
    previous, tick = -1, -1
    for row in rows:
        f = _number(row["frame"], "frame", integer=True)
        t = _number(row["tick"], "tick", integer=True)
        _require(f > previous and t >= tick, "渲染帧应递增，模拟步不可倒退")
        previous, tick = f, t
        for field in ("cpu_ms", "gpu_ms", "frame_ms", "wait_ms"):
            _number(row[field], field)
        for field in ("missing", "cpu_bytes", "gpu_bytes", "chunks", "visible", "triangles"):
            _number(row[field], field, integer=True)
        _require(row["frame_ms"] > 0 and row["visible"] <= r["instances"] and row["chunks"] <= (16 if low else 64),
                 f"第 {f} 帧的时间、可见数或驻留数异常")
        passes = row["passes"]
        _require(isinstance(passes, dict) and passes and
                 sum(_number(ms, "pass 耗时") for ms in passes.values()) > 0, f"第 {f} 帧缺少实际 GPU 计时")
    stats = r["stats"]
    for field in ("cpu_ms", "gpu_ms", "frame_ms"):
        times = sorted(x[field] for x in rows)
        _require(times[-1] > 0 and len(set(times)) > 1, f"{field} 没有可核对的独立样本")
        for key, percent in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100)):
            expected = times[math.ceil(len(times) * percent / 100) - 1]
            _require(math.isclose(_number(stats[field][key], key), expected, abs_tol=0.001),
                     f"{out.name} {field}.{key} 统计不符，按最近秩应为 {expected} ms")
    _require(stats["slow_frames"] == sum(x["frame_ms"] > 16.67 for x in rows) and
             stats["missing_frames"] == sum(x["missing"] > 0 for x in rows) and
             math.isclose(max(x["wait_ms"] for x in rows), stats["max_wait_ms"], abs_tol=0.001),
             f"{out.name} 的慢帧、缺块帧或最长等待统计不一致")
    for device in ("cpu", "gpu"):
        peak = max(x[device + "_bytes"] for x in rows)
        measured = _number(stats[device + "_peak"], device + "_peak", 1, True)
        _require(0 < peak <= measured and 0 <= r[device + "_final"] <= measured,
                 f"{device} 峰值或回收后计费无效")
        if low:
            _require(measured <= _number(r[device + "_budget"], device + "_budget", 1, True),
                     f"低空 {device} 超出字节预算")
    _require(max(x["triangles"] for x in rows) > 0 and max(x["visible"] for x in rows) > 0, "没有实际可见的几何")
    if low:
        route = iter(_coord(x["camera"]) for x in rows)
        for goal in ((0, 0), (7, 7), (0, 0), (7, 7), (0, 0)):
            _require(goal in route, f"低空未完成沿对角线两轮往返，缺少相机块 {goal}")
        _require(_coord(r["start"]) == (0, 0), "低空起点应为 (0,0)")
        _events(out, (0, 0), gpu=True)
    else:
        _require(any(x["chunks"] == 64 and x["visible"] >= 10000 and x["triangles"] >= x["visible"]
                     for x in rows), "高空全景没有覆盖实际万级可见实例")
    return stats["frame_ms"]["p99"]


def _m4(g):
    gpu = _hardware_5080(g)
    luid = f"{gpu['luid']['high'] & 0xffffffff:08x}:{gpu['luid']['low']:08x}"
    world, _ = g.city("city", 10000)
    signature = None
    samples = {}
    for width, height in ((1920, 1080), (2560, 1440)):
        for scenario in ("high", "low"):
            for cache in ("cold", "warm"):
                name = f"{scenario}-{height}p-{cache}"
                out = g.folder / name
                started = time.monotonic()
                g.cli(name, "city", "bench", "--world", world, "--out", out, "--adapter-luid", luid,
                      "--scenario", scenario, "--width", width, "--height", height, "--cache", cache,
                      "--no-debug-layer")
                elapsed = time.monotonic() - started
                r = _json(out)
                chosen = r["adapter"]
                _require(all(chosen[k] == gpu[k] for k in ("name", "vendor_id", "device_id", "luid")) and
                         not chosen["is_software"] and not chosen["is_warp_entry"] and chosen["driver_version"],
                         f"{name} 的实际适配器、驱动或 LUID 与探测不符")
                _require((r["scenario"], r["width"], r["height"], r["cache"]) == (scenario, width, height, cache),
                         f"{name} 的场景、尺寸或冷暖设置不符")
                _require(r["sync_capture"] is False and r["gpu_validation"] is False and
                         (_number(r["warmup_frames"], "warmup_frames", integer=True) > 0) == (cache == "warm"),
                         f"{name} 须禁用同步抓图和 GPU 验证，分别记录冷启动及预热后样本")
                _require(r["instances"] == 10000 and r["meshes"] >= 2 and r["texture_bytes"] > 0 and
                         r["revision"] and r["build"] and r["quality"], f"{name} 缺少真实几何、纹理或配置")
                current = [r[k] for k in ("revision", "build", "quality", "instances", "meshes", "texture_bytes")]
                if signature is None:
                    signature = current
                _require(signature == current, f"{name} 未使用同一版本、资产及画质")
                p99 = _frames(out, r, scenario == "low")
                samples[name] = {"p99_ms": p99, "seconds": elapsed, "target_met": p99 <= 8.33}
                _save(g.folder / "bench-summary.json", samples)
    warm = [v["p99_ms"] for k, v in samples.items() if k.endswith("-warm")]
    met = sum(t <= 8.33 for t in warm)
    return f"M4 完成 RTX 5080 八组真实压测。预热整帧 P99 为 {min(warm):.2f} 至 {max(warm):.2f} ms，{met}/4 组达到 8.33 ms 挑战目标。"


@contextmanager
def _mcp(g):
    """Keep one stdio server alive for every edit, query and verification."""
    with (g.folder / "mcp.stderr.log").open("xb") as errors:
        proc = subprocess.Popen([str(g.bin / ("vectis-mcp" + g.suffix))], cwd=g.root, env=g.env,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        sequence = 0

        def rpc(method, params, notify=False):
            nonlocal sequence
            sequence += 1
            request = {"jsonrpc": "2.0", "method": method, "params": params}
            if not notify:
                request["id"] = sequence
            timer = threading.Timer(300, proc.kill)
            timer.daemon = True
            timer.start()
            try:
                proc.stdin.write((json.dumps(request) + "\n").encode("utf-8"))
                proc.stdin.flush()
                if notify:
                    return
                raw = proc.stdout.readline(128 << 20)
                _require(raw.endswith(b"\n"), f"{method} 未收到完整 MCP 响应，请查看 mcp.stderr.log")
                reply = json.loads(raw)
            finally:
                timer.cancel()
            _require(reply.get("id") == sequence and reply.get("jsonrpc") == "2.0" and "result" in reply,
                     f"{method} 的响应编号不符或请求失败 {str(reply.get('error', ''))[:400]}")
            return reply["result"]

        def call(tool, **args):
            name = "vectis_" + tool
            result = rpc("tools/call", {"name": name, "arguments": args})
            payload = result.get("structuredContent")
            _require(isinstance(payload, dict) and not result.get("isError"),
                     f"{name} 执行失败 {str(payload)[:500]}")
            with (g.folder / "mcp.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps({"id": sequence, "tool": name,
                                      "revision": payload.get("world_revision"),
                                      "snapshot": payload.get("snapshot_id")}) + "\n")
            return payload

        try:
            init = rpc("initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                      "clientInfo": {"name": "vectis-accept", "version": "1"}})
            _require(init["serverInfo"]["name"] == "vectis-mcp", "MCP 服务名称不匹配")
            rpc("notifications/initialized", {}, True)
            names = {t["name"] for t in rpc("tools/list", {})["tools"]}
            needed = {"vectis_" + key for key in
                      ("world_validate", "build", "session_run", "camera_capture", "pick", "spatial_query", "ecs_inspect")}
            _require(needed <= names, f"缺少 MCP 工具 {sorted(needed - names)}")
            yield call
        finally:
            try:
                proc.stdin.close()
                proc.wait(timeout=6)
            except (OSError, subprocess.TimeoutExpired):
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=6)
            finally:
                proc.stdout.close()


def _city_session(g, call, world, phase, moved=False, full=False, overridden=False):
    root = g.folder / "snapshots"
    build = g.folder / ("full-build" if full else "incremental")
    _require(call("world_validate", world_file=str(world))["valid"], "生成城市未通过世界校验")
    baked = call("build", world_file=str(world), build_dir=str(build), full_rebake=full)
    _require(baked["total_chunks"] == 64 and baked["total_entities"] == 10000 and not baked["rust_rebuilt"],
             f"{phase} 须保留 10000 实例，图层编辑不可触发 Rust 重编译")
    if phase in ("layout", "repair"):
        changed = {(c["x"], c["z"]) for c in baked["updated_chunks"]}
        _require(baked["incremental"] and {(0, 0), (1, 0)} <= changed and baked["shared_meshes_written"] == 0,
                 f"{phase} 应仅增量更新，至少标脏新旧两块且复用网格")
    camera = dict(position=dict(x=256.0, y=100.0, z=128.0), forward=dict(x=0, y=-1, z=0),
                  up=dict(x=0, y=0, z=-1), ortho_width=32, ortho_height=32, near_plane=0.1, far_plane=500.0)
    report = call("session_run", build_dir=str(build), world_revision=baked["world_revision"],
                  snapshot_root=str(root), target_tick=300, seed=42, mode="replay", adapter={"mode": "warp"},
                  views=[dict(name="city", camera=camera, width=512, height=512,
                              channels=["rgb", "entity_id", "wireframe_bounds"])])
    snap = report["snapshot"]
    sid = snap["snapshot_id"]
    _require(snap["world_revision"] == baked["world_revision"] and snap["tick"] == 300 and
             len(snap["entities"]) == 10000 and len(snap["resident_chunks"]) == 64 and _sha(snap["logic_hash"]),
             f"{phase} 快照不属于指定的版本、规模或模拟步")
    sun = [35, 55] if phase == "base" else [65, 42]
    _require(snap["sun_angle_deg"] == sun, f"{phase} 太阳角度错误")
    view = snap["views"][0]
    _require(view["snapshot_id"] == sid and view["width"] == view["height"] == 512 and view["camera"] == camera,
             f"{phase} 视图或机位错误")
    rgb = _check_png(_path(root, view["channels"]["rgb"]), 512, 512)
    wire = _check_png(_path(root, view["channels"]["wireframe_bounds"]), 512, 512)
    _require(wire != rgb, f"{phase} 缺少实际线框覆盖")
    common = dict(snapshot_root=str(root), snapshot_id=sid)
    query = {"kind": "overlap_all", "region": {"min": {"x": 250, "y": -1, "z": 126},
                                               "max": {"x": 264, "y": 100, "z": 130}}}
    result = call("spatial_query", query=query, **common)
    _require(result["snapshot_id"] == sid and result["complete"] and result["missing_chunks"] == [],
             f"{phase} 重叠查询不完整")
    hits = [hit for hit in result["hits"] if {hit["entity_a"], hit.get("entity_b")} == {"city_A", "city_B"}]
    _require(len(hits) == int(moved), f"{phase} 对目标建筑的重叠判断错误")
    if moved:
        _require(math.isclose(hits[0]["overlap_extents"]["x"], 0.5, abs_tol=1e-7), "重叠量与实际位移不符")
    active, clear = (320, 192) if moved else (192, 320)
    actual = 260 if moved else 252
    layer = "props_override" if moved or overridden else "base_city"

    def pick(x, field, target, source):
        data = call("pick", view_id=view["view_id"], x=x, y=256, field_path=field, **common)
        _check_id(root, view, x, 256, target)
        _require(data["snapshot_id"] == sid and data["view_id"] == view["view_id"] and
                 data.get("entity_id") == target and data["hit"] == bool(target), f"{phase} 像素 {x} 拾取错误")
        if target:
            origin = data["provenance"]
            _require(origin["layer"] == source and data["field_path"] == field and data["source_stale"] is False,
                     f"{phase} 的 {field} 来源层错误或过期")
            expected_file = _path(world.parent, f"layers/{source}.vlayer")
            _require(Path(origin["file"]).resolve() == expected_file.resolve() and
                     0 <= origin["byte_start"] < origin["byte_end"] <= expected_file.stat().st_size,
                     f"{phase} 字段源码位置无效")
        return data

    position = pick(active, "position.x", "city_A", layer)
    _require(position["effective_value"] == actual, "目标建筑 X 与场景不一致")
    z = pick(active, "position.z", "city_A", "base_city")
    _require(z["effective_value"] == 128, "编辑 X 不得改写 Z")
    background = pick(clear, "position.x", None, None)
    inspect = call("ecs_inspect", entity_id="city_B", include_world_globals=True, **common)
    neighbor = next(e for e in inspect["entities"] if e["entity_id"] == "city_B")
    bmin, bmax = neighbor["aabb"]["min"]["x"], neighbor["aabb"]["max"]["x"]
    _require(abs(bmin - 260.5) < 1e-6 and abs(bmax - 262.5) < 1e-6, "city_B 边界与基准街区不符")
    _save(g.folder / (phase + ".json"), dict(build=baked, snapshot_id=sid, view=view, sun_angle_deg=sun,
                                             logic_hash=snap["logic_hash"], pick=position, z=z, background=background,
                                             overlap=result, neighbor=neighbor))
    return dict(snapshot_id=sid, revision=baked["world_revision"], logic=snap["logic_hash"], sun=sun,
                pick=dict(entity_id="city_A", field_path="position.x", effective_value=actual, layer=layer),
                neighbor=dict(entity_id="city_B", x=(bmin+bmax)/2, half_x=(bmax-bmin)/2),
                overlap=hits[0]["overlap_extents"]["x"] if hits else None)


def _m5(g, agent):
    # The independently launched stdio session is distinct from the Rust regression.
    fixture, _ = g.city("test-city", 10000)
    evidence = g.folder / "rust-mcp"
    evidence.mkdir()
    g.cmd("mcp-test", ["cargo", "test", "--offline", "--locked", "--release", "-p", "vectis-mcp",
                       "--test", "m5_city", "m5_city_mcp_live", "--", "--exact", "--format", "pretty"],
          extra=dict(VECTIS_CITY_WORLD=str(fixture), VECTIS_CITY_EVIDENCE=str(evidence)), timeout=1200)
    output = _path(g.folder, "mcp-test.log").read_text(encoding="utf-8", errors="replace")
    _require(re.search(r"(?m)^test m5_city_mcp_live \.\.\. ok$", output) and any(evidence.iterdir()),
             "没有实际运行 m5_city_mcp_live 或未导出真实 MCP 证据")
    world, _ = g.city("agent-city", 10000)
    layer = _path(world.parent, "layers/props_override.vlayer")
    initial = layer.read_text(encoding="utf-8-sig")
    _require(not re.search(r"(?m)^\s*(?:entity|override|lighting|remove)\b", initial), "初始覆盖层应为空")

    def decide(phase, fallback, **data):
        observation = dict(phase=phase, **data)
        _save(g.folder / f"observe-{phase}.json", observation)
        result = agent(observation) if agent is not None else fallback
        _require(isinstance(result, dict), f"{phase} 决策不是对象")
        return result

    with _mcp(g) as call:
        base = _city_session(g, call, world, "base")
        plan = decide("layout", dict(entity_id="city_A", axis="position.x", value=260, sun=[65, 42]),
                      pick=base["pick"], neighbor=base["neighbor"], sun=base["sun"], target_x=260)
        _require(plan.get("entity_id") == "city_A" and plan.get("axis") == "position.x" and
                 plan.get("value") == 260 and plan.get("sun") == [65, 42], "布局决策不满足指定实体、目标位置或太阳角")
        lighting = "\nlighting {\n    sun_angle azimuth=65.0 elevation=42.0\n}\n"

        def edit(x):
            patch = "" if x is None else f'\noverride "city_A" {{\n    position x={float(x):.1f}\n}}\n'
            layer.write_text(initial + lighting + patch, encoding="utf-8")

        edit(plan["value"])
        moved = _city_session(g, call, world, "layout", moved=True)
        fix = decide("repair", dict(entity_id="city_A", action="remove_override"), pick=moved["pick"],
                     overlap=dict(entity_a="city_A", entity_b="city_B", x=moved["overlap"]),
                     sun=moved["sun"], original_x=252)
        action = fix.get("action")
        _require(fix.get("entity_id") == "city_A" and (action == "remove_override" or
                 (action == "set_x" and fix.get("value") == 252)), "修复只能撤销该覆盖或恢复 city_A 原来的 X")
        edit(None if action == "remove_override" else fix["value"])
        fixed = _city_session(g, call, world, "repair", overridden=action == "set_x")
        full = _city_session(g, call, world, "full", full=True, overridden=action == "set_x")
        _require(len({r["snapshot_id"] for r in (base, moved, fixed, full)}) == 4, "重复使用历史快照")
        _require(len({r["revision"] for r in (base, moved, fixed)}) == 3 and
                 len({r["logic"] for r in (base, moved, fixed)}) == 3, "修改前后缺少不同版本或逻辑状态")
        _require(fixed["revision"] == full["revision"] and fixed["logic"] == full["logic"],
                 "相同源码增量和全量构建结果不一致")
        result = decide("verify", dict(verdict="PASS", reason="脚本断言通过"), pick=fixed["pick"], sun=fixed["sun"],
                        complete=True, overlap=False, old_pixel_clear=True, full_bake_matches=True)
        _require(result.get("verdict") == "PASS" and isinstance(result.get("reason"), str) and result["reason"].strip(),
                 "复核未返回有依据的 PASS")
        _save(g.folder / "m5-summary.json", dict(driver="agent_callback" if agent is not None else "script",
              action=action, snapshots=[base, moved, fixed, full], verdict=result["verdict"]))
    if agent is None:
        return "M5 脚本与真实 MCP 会话回归通过。未调用外部 Coding Agent，尚不能判定 V0.1 全面验收通过。"
    return "M5 通过。万实例城市经真实 MCP 完成定位、编辑、重叠修正和全量重烤复验，外部 Agent 完成三次决策。"


def verify(root: Path, folder: Path, milestone: str, *, agent=None) -> str:
    """Accept one milestone in an isolated candidate. Leave all raw measurements in folder."""
    try:
        _require(milestone in ("M2", "M3", "M4", "M5"), f"未知里程碑 {milestone}")
        root = Path(root).resolve(strict=True)
        dest = Path(folder).absolute()
        dest.mkdir(parents=True, exist_ok=True)
        _require(dest.resolve(strict=True) == dest and not dest.is_relative_to(root) and
                 not root.is_relative_to(dest), "验收证据目录必须独立于代码目录，且不得重定向")
        _require(agent is None or (milestone == "M5" and callable(agent)), "Agent 仅用于 M5 验收")
        # An agent callback may own its own output directory alongside these artifacts.
        results = dest / "evidence"
        results.mkdir(exist_ok=False)
        # Keep MSVC object paths short even when reports are nested in a long run path.
        with tempfile.TemporaryDirectory(prefix="vcargo-") as tmp:
            gate = _Gate(root, results, Path(tmp))
            if milestone == "M5":
                summary = _m5(gate, agent)
            else:
                summary = {"M2": _m2, "M3": _m3, "M4": _m4}[milestone](gate)
        _save(results / "verified.json", {"milestone": milestone, "summary": summary,
                                         "agent_callback": agent is not None})
        return summary
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"{milestone} 实测失败，请核对产物和报告字段。{type(exc).__name__} {exc}") from exc
