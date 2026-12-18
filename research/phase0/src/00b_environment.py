"""Step 00b - record the execution environment.

Writes results/environment.json (no timestamps) and checks the installed
package versions against requirements.txt.  A version mismatch is reported in
the JSON and on stderr, and the script exits with status 1 unless
``--allow-mismatch`` is given: numbers produced with other versions are not
covered by the reproduction claims.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import os
import platform
import sys

import common as C

PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "joblib", "threadpoolctl"]


def pinned_versions() -> dict:
    pins = {}
    for line in (C.ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, version = line.split("==")
            pins[name.strip().lower()] = version.strip()
    return pins


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--allow-mismatch", action="store_true")
    args = parser.parse_args()

    import threadpoolctl  # imported late: common.py has already pinned the thread pools

    installed = {name: metadata.version(name) for name in PACKAGES}
    pins = pinned_versions()
    mismatches = {name: dict(installed=installed.get(name), pinned=version)
                  for name, version in pins.items() if installed.get(name) != version}
    python_pin = None
    for line in (C.ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("# python=="):
            python_pin = line.split("==")[1].strip()
    if python_pin and python_pin != platform.python_version():
        mismatches["python"] = dict(installed=platform.python_version(), pinned=python_pin)

    C.write_json(C.RESULTS_DIR / "environment.json", dict(
        python=dict(version=platform.python_version(), implementation=platform.python_implementation(),
                    compiler=platform.python_compiler()),
        platform=dict(system=platform.system(), release=platform.release(), machine=platform.machine(),
                      libc=" ".join(platform.libc_ver())),
        cpu_count=os.cpu_count(),
        gpu="none (not used; linear / classical models only)",
        packages=installed,
        thread_pools=[dict(user_api=p.get("user_api"), internal_api=p.get("internal_api"),
                           version=p.get("version"), num_threads=p.get("num_threads"),
                           threading_layer=p.get("threading_layer"))
                      for p in threadpoolctl.threadpool_info()],
        thread_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        nn_search_worker_processes=C.NN_WORKERS,
        requirements_pins=pins,
        matches_requirements=not mismatches,
        mismatches=mismatches,
    ))
    print("[ok] wrote results/environment.json; matches requirements.txt:", not mismatches)
    if mismatches:
        print("[warn] version mismatches:", mismatches, file=sys.stderr)
        return 0 if args.allow_mismatch else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
