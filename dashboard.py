"""Loopback web interface for running the KV-cache experiments on this host."""
import argparse
import json
import mimetypes
import os
import platform
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / ".dashboard-runs"
TOKEN = secrets.token_hex(24)
MAC = sys.platform == "darwin"
DEVICE = "mps" if MAC else ("cuda" if shutil.which("nvidia-smi") else "cpu")
DEVICES = ["cpu", "mps"] if MAC else ["cpu", "cuda"]
LOCK = threading.RLock()
active = None

# The field list drives both the browser controls and server-side validation.
TASKS = {
    "repeat": ("Repeated generation", "Benchmark all three formats with 32-token samples. Use Generate text for a complete answer.", ["device","prompt"]),
    "calibrate": ("Prepare native FP8 checkpoint", "Attach verified per-layer scales to the FP16 weights.", []),
    "native_quality": ("Native perplexity", "Score held-out WikiText with native vLLM.", ["native"]),
    "cache_capacity": ("Standalone cache capacity", "Search batch and context under a 2 GiB allocator budget.", ["device"]),
    "native_context": ("Native context at fixed batch", "Verify the engine pool context ceiling at the selected batch.", ["native","batch"]),
    "generate": ("Generate text", "Stream a greedy completion and measure decode tokens per second after the first token.", "device format tokens prompt".split()),
    "attention": ("Resident attention", "Measure FP16, software FP8 and INT8 attention with a populated cache.", ["device", "batch", "context", "block"]),
    "growing": ("Growing cache", "Measure cache append and attention together across consecutive decode steps.", ["device", "batch", "context"]),
    "quality": ("Held-out perplexity", "Score the three cache formats on the pinned WikiText test windows.", ["device"]),
    "parity": ("Generation parity", "Compare greedy outputs from all three cache formats across the project prompts.", ["device", "tokens"]),
    "validate": ("Kernel correctness", "Compare the selected kernel with its numerical reference.", ["device", "check"]),
    "tutorials": ("Triton tutorials", "Run vector addition, fused softmax and matrix multiplication.", ["device"]),
    "offline": ("vLLM offline baseline", "Measure native vLLM throughput and batch latency with FP16 weights.", ["native"]),
    "serve": ("vLLM serving baseline", "Start a loopback server, verify a completion and run the serving benchmark.", ["native"]),
    "capacity": ("vLLM resident capacity", "Exercise a batch at a fixed context on CUDA and check for preemptions.", ["native", "context"]),
    "nsight": ("Nsight Compute", "Capture hardware counters for one warmed CUDA attention launch.", ["format", "batch", "context", "block"]),
    "model": ("Prepare checkpoint", "Download and verify the pinned Qwen checkpoint, then prepare FP16 weights.", []),
    "dataset": ("Prepare WikiText", "Download the pinned dataset and prepare calibration and test windows.", []),
}
OPTIONS = {
    "device": DEVICES, "format": ["int8", "fp16", "fp8"], "native": ["auto", "fp8"],
    "tokens": ["eos", "4", "16", "32", "64", "128"], "batch": ["1", "4", "8"],
    "context": ["128", "512", "2048", "8192", "32768"], "block": ["16", "32", "64"],
    "check": ["quantization", "attention", "growing_cache", "fp8"],
}
DEFAULTS = dict(device=DEVICE, format="int8", tokens="32", batch="1", context="2048", block="32",
                native="auto", check="quantization", prompt="Explain how a transformer uses its KV cache during decoding.")

def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

def interpreter(native):
    override = os.getenv("KVQT_VLLM_PYTHON" if native else "KVQT_PYTHON")
    if override:
        return Path(override).absolute()
    if native:
        for path in (ROOT / ".venv-l4-vllm/bin/python", ROOT / ".venv/bin/python"):
            if path.with_name("vllm").is_file():
                return path
    local = ROOT / ".venv/triton-check/bin/python"
    return local if MAC and not native and local.exists() else Path(sys.executable)

def command(task, data, folder):
    if task not in TASKS or not isinstance(data, dict):
        raise ValueError("Unknown experiment.")
    fields = TASKS[task][2]
    if set(data) - set(fields):
        raise ValueError("Unexpected experiment setting.")
    v = {key: data.get(key, DEFAULTS[key]) for key in fields}
    for key, value in v.items():
        if not isinstance(value, str) or (key in OPTIONS and value not in OPTIONS[key]):
            raise ValueError(f"Invalid {key}.")
    if "prompt" in v and not 1 <= len(v["prompt"].strip()) <= 4000:
        raise ValueError("Enter a prompt of 1 to 4000 characters.")
    if task == "parity" and v["tokens"] == "eos":
        raise ValueError("Choose a numeric token limit for parity checks.")
    device = v.get("device", DEVICE)
    if task in ("attention", "growing") or (task == "validate" and v["check"] == "fp8"):
        if device == "cpu":
            raise ValueError("This experiment requires Metal or CUDA.")
    if task in ("capacity", "nsight", "native_quality", "native_context") and DEVICE != "cuda":
        raise ValueError("Run this experiment on the CUDA host.")
    native = task in ("offline", "serve", "capacity", "native_quality", "native_context")
    native_model = ".models/qwen-calibrated-kv" if v.get("native") == "fp8" else ".models/qwen-fp16"
    py = interpreter(native)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PATH=str(py.parent) + os.pathsep + os.environ["PATH"])
    env.pop("TRITON_INTERPRET", None)
    if not native and MAC and py == ROOT / ".venv/triton-check/bin/python":
        env["PYTHONPATH"] = os.pathsep.join(str(p) for p in sorted((ROOT / ".venv/lib").glob("python*/site-packages")))
    if device == "cpu" and not native:
        env["TRITON_INTERPRET"] = "1"
    dev = ["--device", device]
    output = ["--output", str(folder / "result.json")]
    if task in ("generate", "parity", "repeat"):
        reports = [ROOT / "perplexity.json", ROOT / "results/perplexity.json"]
        if RUNS.exists():
            reports[:0] = sorted(RUNS.glob("*/result.json"), key=lambda p: p.parent.name, reverse=True)
        for report in reports:
            if report.parent.parent == RUNS:
                meta = read_meta(report.parent)
                if meta["task"] != "quality" or meta["status"] != "Completed":
                    continue
            if report.is_file():
                break
        else:
            raise ValueError("Run Held-out perplexity first to create a calibration report.")
        args = ["generate_comparison.py", *dev, "--calibration", str(report)]
        if task == "repeat":
            return [str(py), *args, "--demo", "--repeat-output", str(folder/"result.json"), "--prompt", v["prompt"]], env, v
        args += ["--until-eos"] if v["tokens"] == "eos" else ["--max-new-tokens", v["tokens"]]
        args += ["--demo", "--cache-format", v["format"], "--prompt", v["prompt"]] if task == "generate" else output
    elif task in ("attention", "nsight", "growing"):
        args = ["benchmark_growing.py" if task == "growing" else "profile_attention.py",
                "--device", "cuda" if task == "nsight" else device, "--batches", v["batch"], "--contexts", v["context"]]
        if task != "growing":
            args += ["--blocks", v["block"], "--layouts"]
            args += [{"int8": "gather"}.get(v["format"], v["format"])] if task == "nsight" else ["fp16", "fp8", "gather"]
        if task == "nsight":
            if not shutil.which("ncu"):
                raise ValueError("Nsight Compute (ncu) is missing from the host PATH.")
            return ["ncu", "--nvtx", "--nvtx-include", "kvqt_decode/", "--launch-count", "1", "--set", "full",
                    "--cache-control", "none", "-o", str(folder / "profile"), str(py), *args, "--ncu"], env, v
        if task == "growing":
            args.append("--split-phases")
        args += output
    elif task == "quality":
        args = ["evaluate_perplexity.py", *dev, "--tokens", ".models/wikitext/windows.json", *output]
    elif task == "validate":
        args = [f"validate_{v['check']}.py", *dev, *output]
    elif task == "tutorials":
        args = ["tutorials.py", "all", *dev, *output]
    elif task == "cache_capacity":
        if device == "cpu":
            raise ValueError("Choose a GPU for the allocator budget.")
        args = ["measure_cache_capacity.py", *dev, *output]
    elif task in ("native_quality", "calibrate"):
        report = ROOT/"perplexity.json"
        if not report.exists():
            report = ROOT/"results/perplexity.json"
        args = ["native_quality.py", "prepare" if task=="calibrate" else v["native"], "--report",str(report), *output]
    elif task == "native_context":
        args = ["probe_l4_capacity.py", v["native"], "128", "--fixed-batch",v["batch"]]
    elif task == "serve":
        return ["bash", "run_serving.sh", native_model, str(folder / "serving"), v["native"]], env, v
    elif task == "capacity":
        args = ["probe_l4_capacity.py", v["native"], v["context"]]
    elif task == "offline":
        args = ["benchmark.py", "--model", native_model, "--kv-cache-dtype", v["native"],
                "--output-dir", str(folder / "offline")]
    else:
        args = ["prepare_model.py" if task == "model" else "prepare_wikitext.py"]
    return [str(py), *args], env, v

def read_meta(folder):
    return json.loads((folder / "run.json").read_text())

def save(folder, meta):
    tmp = folder / "run.tmp"
    tmp.write_text(json.dumps(meta))
    tmp.replace(folder / "run.json")

def sample_process(pid, cuda):
    row = {"time": time.time()}
    try:
        fields = subprocess.check_output(["ps", "-p", str(pid), "-o", "%cpu=", "-o", "rss="],
                                         stderr=subprocess.DEVNULL, text=True, timeout=1).split()
        if len(fields) == 2:
            row.update(cpu=float(fields[0]), rss_mib=int(fields[1]) / 1024)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    if cuda:
        try:
            lines = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, text=True, timeout=1).splitlines()
            if lines:
                util, memory = lines[0].split(",")
                row.update(gpu=float(util), gpu_mib=float(memory))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return row


def read_tail(path, size):
    if not path.exists():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - size))
        return stream.read().decode(errors="replace")


def records(path):
    rows = []
    for line in (path.read_text().splitlines() if path.name == "events.jsonl" and path.exists() else read_tail(path, 100_000).splitlines()):
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # Ignore an incomplete record at either end of the window.
    return rows


def monitor(proc, folder, meta):
    global active
    cuda = meta["settings"].get("device", DEVICE) == "cuda" and shutil.which("nvidia-smi")
    with (folder / "samples.jsonl").open("w", buffering=1) as samples:
        while proc.poll() is None:
            row = sample_process(proc.pid, cuda)
            if len(row) > 1:
                samples.write(json.dumps(row) + "\n")
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                continue
    code = proc.returncode
    with LOCK:
        meta.update(status="Cancelled" if meta["status"] == "Stopping" else ("Completed" if code == 0 else "Failed"),
                    exit_code=code, finished=now())
        save(folder, meta)
        active = None

def start(task, data):
    global active
    with LOCK:
        if active:
            raise ValueError("Another experiment is running.")
        key = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        folder = RUNS / key
        cmd, env, settings = command(task, data, folder)
        folder.mkdir(parents=True)
        meta = dict(id=key, task=task, settings=settings, started=now(), status="Running")
        env["KVQT_EVENT_FILE"] = str(folder / "events.jsonl")
        meta["command"] = cmd
        with (folder / "output.log").open("wb") as stream:
            try:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, start_new_session=True)
            except OSError as exc:
                stream.write(str(exc).encode())
                meta.update(status="Failed", finished=now())
                save(folder, meta)
                return meta
        meta["pid"] = proc.pid
        save(folder, meta)
        active = (proc, folder, meta)
        threading.Thread(target=monitor, args=active, daemon=True).start()
        return meta.copy()

def stop(key):
    with LOCK:
        if not active or active[2]["id"] != key:
            return
        proc, folder, meta = active
        meta["status"] = "Stopping"
        save(folder, meta)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        def force():
            with LOCK:
                if active and active[0] is proc and proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
        timer = threading.Timer(4, force)
        timer.daemon = True
        timer.start()

def runs():
    rows = []
    for path in sorted(RUNS.glob("*/run.json"), reverse=True):
        meta = read_meta(path.parent)
        if meta["status"] in ("Running", "Stopping") and (not active or meta["id"] != active[2]["id"]):
            meta["status"] = "Interrupted"
        rows.append(meta)
    return rows

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_data(self, data, mime, status=200, attachment=False):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if attachment:
            self.send_header("Content-Disposition", "attachment")
        self.end_headers()
        self.wfile.write(data)

    def reply(self, obj, status=200):
        self.send_data(json.dumps(obj).encode(), "application/json", status)

    def local(self):
        host = self.headers.get("Host", "").split(":")[0]
        if host not in ("127.0.0.1", "localhost"):
            self.reply({"error": "Use localhost or an SSH loopback forward."}, 403)
            return False
        return True

    def do_GET(self):
        if not self.local():
            return
        path = unquote(urlsplit(self.path).path)
        if path in ("/", "/app.js", "/trace.js", "/gpu.png", "/style.css"):
            asset = ROOT / "dashboard" / ("index.html" if path == "/" else path[1:])
            return self.send_data(asset.read_bytes(), mimetypes.guess_type(str(asset))[0])
        if path == "/api/state":
            with LOCK:
                return self.reply(dict(tasks=TASKS, options=OPTIONS, defaults=DEFAULTS, token=TOKEN,
                                       host=platform.node(), platform=platform.system(), runs=runs()))
        match = re.fullmatch(r"/runs/(\d{8}-\d{6}-[0-9a-f]{6})(?:/(.+))?", path)
        if match:
            folder = RUNS / match[1]
            if folder.is_dir():
                if not match[2]:
                    files = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file() and p.suffix != ".tmp")
                    logs = [p for p in folder.glob("*/*.log") if p.is_file()]
                    nested = max(logs, key=lambda p: p.stat().st_mtime) if logs else None
                    return self.reply(dict(log=read_tail(folder / "output.log", 65536), files=files,
                                           child_log=read_tail(nested, 16384) if nested else "",
                                           child_name=str(nested.relative_to(folder)) if nested else "",
                                           samples=records(folder / "samples.jsonl")[-240:],
                                           events=records(folder / "events.jsonl")))
                file = (folder / match[2]).resolve()
                if folder in file.parents and file.is_file():
                    return self.send_data(file.read_bytes(), "application/octet-stream", attachment=True)
        self.reply({"error": "Missing resource"}, 404)

    def do_POST(self):
        if not self.local():
            return
        if self.headers.get("X-KVQT") != TOKEN:
            return self.reply({"error": "Reload the dashboard."}, 403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 32768:
                raise ValueError("Invalid request size.")
            req = json.loads(self.rfile.read(size))
            if self.path == "/api/run":
                return self.reply(start(req["task"], req["settings"]), 201)
            if self.path == "/api/stop":
                stop(req["id"])
                return self.reply({"ok": True})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return self.reply({"error": str(exc)}, 400)
        self.reply({"error": "Missing resource"}, 404)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(url, flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if active:
            stop(active[2]["id"])
        server.server_close()
