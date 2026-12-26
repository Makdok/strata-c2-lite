"""Measures reading and writing speed through the server, the way a chat client sees it, and prints a table ready to paste.

  start.ps1, then:   .venv\\Scripts\\python.exe bench.py [--sizes 18000,58000] [--write 600] [--json result.json]

It works with any OpenAI-compatible server, so the same prompts can be sent to llama-server:   bench.py --url http://127.0.0.1:8080
Reading speed = tokens of the prompt / time to the first word. Writing speed = the tokens after the first one / the time they took.
The prompts are source files of this repository, cut at the asked size. Each prompt starts with a line of its own, so nothing is reused from
the one before. Temperature 0. Standard library only.
"""
import argparse
import ctypes
import http.client
import json
import platform
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHARS_PER_TOKEN = 3.93          # of this text with this tokenizer, only to cut near the asked size: the server counts the real number


def source_text(chars):
    files = [f for d in ("serve", "strata_control") for f in sorted((ROOT / "terminal" / d).glob("*.py")) if not f.name.startswith("test_")]
    out, n = [], 0
    for f in files:
        t = f"\n=== {f.relative_to(ROOT).as_posix()}\n" + f.read_text(encoding="utf-8")
        out.append(t[:chars - n])
        n += len(out[-1])
        if n >= chars:
            return "".join(out)
    raise SystemExit(f"not enough text for {chars} characters")


def ask(url, model, text, max_tokens):
    """One streamed answer: (prompt tokens, answer tokens, seconds to the first word, seconds in all)."""
    u = urllib.parse.urlsplit(url)
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True}, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": text}]}
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600)
    t0 = time.perf_counter()
    c.request("POST", u.path.rstrip("/") + "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise SystemExit(f"the server answered {r.status}: {r.read()[:500].decode('utf-8', 'replace')}")
    first, usage = None, None
    for line in r:
        if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
            continue
        j = json.loads(line[5:])
        usage = j.get("usage") or usage
        for ch in j.get("choices", []):
            d = ch.get("delta") or {}
            if first is None and (d.get("content") or d.get("reasoning_content")):
                first = time.perf_counter() - t0
    total = time.perf_counter() - t0
    c.close()
    if first is None or not usage:
        raise SystemExit("no answer, or no token count, from the server")
    return usage["prompt_tokens"], usage["completion_tokens"], first, total


def smi(query):
    try:
        o = subprocess.run([shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return [x.strip() for x in o.splitlines()[0].split(",")]
    except (OSError, IndexError, subprocess.SubprocessError):
        return None


def ram():
    """(installed, free) in GiB, or None on another system than Windows and Linux."""
    if sys.platform.startswith("linux"):
        with open("/proc/meminfo") as f:
            m = {k: int(v.split()[0]) / 2 ** 20 for k, v in (line.split(":") for line in f)}
        return m["MemTotal"], m["MemAvailable"]
    if sys.platform != "win32":
        return None

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]
    s = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.total / 2 ** 30, s.free / 2 ** 30


def machine():
    out = []
    card = smi("name,memory.total,driver_version")
    if card:
        out.append(f"{card[0]}, {round(int(card[1]) / 1024)} GB, driver {card[2]}")
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            out.append(winreg.QueryValueEx(k, "ProcessorNameString")[0].strip())
        out.append(f"{round(ram()[0])} GB of RAM")
        out.append(f"Windows build {sys.getwindowsversion().build}")
    if sys.platform.startswith("linux"):
        with open("/proc/cpuinfo") as f:
            out.append(next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), "unknown processor"))
        out.append(f"{round(ram()[0])} GB of RAM")
        try:
            system = platform.freedesktop_os_release().get("PRETTY_NAME", "Linux")
        except OSError:
            system = "Linux"
        out.append(f"{system}, kernel {platform.release()}" + (" (WSL)" if "microsoft" in platform.release().lower() else ""))
    return " | ".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8093")
    ap.add_argument("--model", default="nemochonk-nano-95b-a7b")
    ap.add_argument("--sizes", default="18000,58000", help="prompt sizes in tokens (the last one of our own table is 235000)")
    ap.add_argument("--write", type=int, default=600, help="answer tokens after each long prompt (default 600)")
    ap.add_argument("--json", help="also write the numbers to this file")
    a = ap.parse_args()

    least, most, stop = [1e9], [0], threading.Event()

    def watch():
        while not stop.wait(2):
            m, r = smi("memory.used"), ram()
            if m:
                most[0] = max(most[0], int(m[0]))
            if r:
                least[0] = min(least[0], r[1])
    threading.Thread(target=watch, daemon=True).start()

    run = int(time.time())
    rows = []

    def one(name, text, n):
        p, w, first, total = ask(a.url, a.model, text, n)
        rows.append(dict(name=name, prompt=p, written=w, first_s=round(first, 2), read=round(p / first), write=round((w - 1) / (total - first), 1) if w > 1 else 0))
        print("  %-22s %7d tokens read, first word %6.1f s, %5d written at %5.1f tok/s" % (name, p, first, w, rows[-1]["write"]), flush=True)

    print("warm-up...", flush=True)
    ask(a.url, a.model, f"Run {run}. Say hello.", 400)
    one("short question", f"Run {run}. Explain in detail how a hash table works, with an example in C.", 1200)
    for i, size in enumerate(int(x) for x in a.sizes.split(",") if x.strip()):
        head = f"Run {run}, part {i + 1}. Here are source files of a server.\n"
        one("%d,000-token prompt" % round(size / 1000), head + source_text(int(size * CHARS_PER_TOKEN)) + "\n\nWhat do these files do? Answer in 300 words, then name the weakest point of the code.", a.write)
    stop.set()

    print("\n" + machine())
    print("\n| | Tokens read | First word | Reading | Writing |\n|---|---:|---:|---:|---:|")
    for r in rows:
        reading = "" if r["prompt"] < 1000 else f"{r['read']:,} tok/s"
        print(f"| {r['name']} | {r['prompt']:,} | {r['first_s']:.1f} s | {reading} | {r['write']:.0f} tok/s ({r['written']:,} tokens) |")
    if most[0]:
        print(f"\nCard: at most {most[0]:,} MiB in use." + (f" RAM: at least {least[0]:.1f} GiB free." if least[0] < 1e9 else ""))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(machine=machine(), rows=rows, card_mib=most[0], ram_free_gib=round(least[0], 1)), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
