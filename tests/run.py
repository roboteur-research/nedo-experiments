"""Run the test files, each in a process of its own (as `python tests/test_x.py` does), and time them.

  tests/run.py                 every file (~2 min alone on the GPU)
  tests/run.py friction rigid  chosen files (test_friction.py, test_rigid.py)

Per file: wall time of the process, its imports, and each test function; exits non-zero if a file fails.
Environment as for the files themselves (CUDA_VISIBLE_DEVICES, TRITON_CACHE_DIR).
"""
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def child(path: Path):
    start = time.perf_counter()
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    times = {"import": time.perf_counter() - start}
    for name, fn in list(vars(module).items()):
        if name.startswith("test_") and callable(fn):
            start = time.perf_counter()
            fn()
            times[name] = time.perf_counter() - start
            print("ok", name, flush=True)
    print("TIMES " + json.dumps(times), flush=True)


def main():
    args = sys.argv[1:]
    if args[:1] == ["--child"]:
        return child(Path(args[1]))
    names = args or sorted(p.stem[5:] for p in HERE.glob("test_*.py"))
    failed, total = [], time.perf_counter()
    for name in names:
        path = HERE / f"test_{name}.py"
        start = time.perf_counter()
        proc = subprocess.run([sys.executable, __file__, "--child", str(path)], capture_output=True, text=True)
        wall = time.perf_counter() - start
        lines = proc.stdout.splitlines()
        times = next((json.loads(l[6:]) for l in lines if l.startswith("TIMES ")), {})
        print(f"{name:18s} {wall:6.1f} s  {'ok' if proc.returncode == 0 else 'FAILED'}"
              + "".join(f"\n    {k:52s} {v:6.1f}" for k, v in times.items()), flush=True)
        if proc.returncode:
            failed.append(name)
            print(proc.stdout[-2000:] + proc.stderr[-4000:])
    print(f"total {time.perf_counter() - total:.1f} s, {len(names) - len(failed)} of {len(names)} files ok"
          + (f", failed: {' '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
