"""Baseline provenance, environment checks, and shared project state."""

from importlib import metadata
import os
import platform
import shutil
import sys
import tomllib

from .storage import (
    RESEARCH, ROOT, STARTER, atomic_bytes, atomic_json, digest, exclusive_lock,
    file_digest, object_digest, read_json, relative,
)


B0 = RESEARCH / "policies" / "b0.py"
NOTEBOOK = ROOT / "notebook-mau.ipynb"
BASELINE_METADATA = RESEARCH / "baseline.json"
STATE = RESEARCH / "state.json"
STATE_LOCK = RESEARCH / "state.json.lock.research"
POLICY_CLASS = "HeatBalanceDispatchPolicy"
BASELINE_HASH = "43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b"
FULL_STEPS = 8640
COMPETITION_TARGET = 0.00953
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def settings():
    config = read_json(RESEARCH / "config.json")
    override = RESEARCH / "local.json"
    if override.exists():
        for section, values in read_json(override).items():
            if section not in ("local", "kaggle") or not isinstance(values, dict):
                raise ValueError(f"Unknown local settings section: {section}")
            config[section].update(values)
    return config


def environment():
    packages = {
        dist.metadata["Name"].lower().replace("_", "-"): dist.version
        for dist in metadata.distributions() if dist.metadata["Name"]
    }
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": packages,
        "numeric_threads": dict.fromkeys(THREADS, "1"),
    }


def doctor():
    env = environment()
    declarations = tomllib.loads((STARTER / "pyproject.toml").read_text(encoding="utf-8"))
    required = dict(dependency.lower().replace("_", "-").split("==", 1)
                    for dependency in declarations["project"]["dependencies"])
    mismatches = {
        name: {"required": version, "installed": env["packages"].get(name)}
        for name, version in required.items() if env["packages"].get(name) != version
    }
    ready = sys.version_info[:2] == (3, 12) and platform.python_implementation() == "CPython" and not mismatches
    return {
        "ready": ready, "python_executable": sys.executable, "environment": env,
        "dependency_mismatches": mismatches, "logical_cpus": os.cpu_count(),
        "venv": sys.prefix != sys.base_prefix, "workspace_free_bytes": shutil.disk_usage(ROOT).free,
        **_physical_memory(),
    }


def _physical_memory():
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in (
                    "physical", "available", "page", "available_page", "virtual", "available_virtual", "extended",
                )
            ]

        memory = MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            return {"physical_memory_bytes": memory.physical, "available_memory_bytes": memory.available}
    return {}


def simulator_fingerprint(starter=STARTER):
    code_paths = list((starter / "smart_buildings").rglob("*.py"))
    input_paths = [starter / name for name in ("pyproject.toml", "uv.lock", "score_leaderboard.py")]
    starter_hashes = {
        path.relative_to(starter).as_posix(): digest(path.read_bytes().replace(b"\r\n", b"\n"))
        for path in sorted(code_paths + input_paths)
    }
    return object_digest(starter_hashes)


def text_digest(path):
    return digest(path.read_bytes().replace(b"\r\n", b"\n"))


def freeze_baseline():
    notebook = read_json(NOTEBOOK)
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    sources = [cell.encode("utf-8") for cell in cells if f"class {POLICY_CLASS}(" in cell or
               f"class {POLICY_CLASS}:" in cell]
    if len(sources) != 1 or digest(sources[0]) != BASELINE_HASH:
        raise ValueError("Notebook policy cell differs from the published B0 fingerprint")
    if B0.exists() and file_digest(B0) != BASELINE_HASH:
        raise ValueError("Frozen B0 has been modified. Restore its original bytes before continuing")
    if not B0.exists():
        atomic_bytes(B0, sources[0])
    policy = {"path": relative(B0), "class": POLICY_CLASS, "sha256": BASELINE_HASH}
    with exclusive_lock(STATE_LOCK):
        previous = read_json(BASELINE_METADATA) if BASELINE_METADATA.exists() else {}
        provenance = {
            "policy": policy, "notebook": relative(NOTEBOOK), "notebook_sha256": file_digest(NOTEBOOK),
            "starter_simulator_sha256": simulator_fingerprint(),
            "team_public_score": previous.get("team_public_score", {
                "score": COMPETITION_TARGET, "source": "team_reported",
                "submission_ref": None, "notebook_version": None,
            }),
        }
        if "verified_public_score" in previous:
            provenance["verified_public_score"] = previous["verified_public_score"]
        atomic_json(BASELINE_METADATA, provenance)
        if not STATE.exists():
            atomic_json(STATE, {"baseline": policy, "best_local": None, "best_public": None,
                                "active_rounds": {}, "pending_submissions": []})
    return provenance


def freeze_policy(definition):
    source = (ROOT / definition["path"]).resolve()
    policy_class = definition["class"]
    if source.suffix.lower() != ".py" or not policy_class.isidentifier():
        raise ValueError(f"Invalid policy source or class: {definition}")
    content = source.read_bytes().replace(b"\r\n", b"\n")
    compile(content, str(source), "exec")
    fingerprint = digest(content)
    expected = definition.get("sha256")
    if expected and fingerprint != expected:
        raise ValueError(f"Frozen policy content changed: {source}")
    target = B0 if fingerprint == BASELINE_HASH else RESEARCH / "policies" / "frozen" / f"{fingerprint}.py"
    if not target.exists():
        atomic_bytes(target, content)
    if file_digest(target) != fingerprint:
        raise ValueError(f"Invalid frozen source at {target}")
    return {"path": relative(target), "class": policy_class, "sha256": fingerprint}
