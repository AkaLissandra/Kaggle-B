"""Load reproducible scenario selections and check weather-window leakage."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path, PureWindowsPath
import re
from typing import Any

from .storage import atomic_bytes


Scenario = dict[str, Any]
_CONFIRMATION_BUILDINGS = {"building_train_7", "building_train_8"}
_PILOT = ("building_train_1/atlanta_2", "building_train_4/denver_2")
_SCENARIO_ID = re.compile(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+")
_HOUR = timedelta(hours=1)
_GIN_PATH_LITERAL = re.compile(
    r"^(?P<prefix>(?P<key>weather_csv_path|floor_plan_filepath|zone_map_filepath|metrics_path)[ \t]*=[ \t]*)"
    r"(?P<quote>['\"])(?P<path>[^\r\n]*?)(?P=quote)(?P<suffix>[ \t]*(?:#[^\r\n]*)?)(?=\r?$)",
    re.MULTILINE,
)


def _yaml(path: Path) -> dict:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def shipped_scenario_ids(starter: Path) -> list[str]:
    """Return the shipped pairs in their official order, without a cross product."""
    pairs = _yaml(starter / "smart_buildings" / "training_set.yaml")["scenarios"]
    return _check_ids([f"{row['building']}/{row['weather']}" for row in pairs])


def _check_ids(ids: list[str]) -> list[str]:
    if not isinstance(ids, list) or not ids:
        raise ValueError("A split must be a nonempty list of building/weather IDs")
    if any(not isinstance(item, str) or not _SCENARIO_ID.fullmatch(item) for item in ids):
        raise ValueError(f"Invalid scenario IDs in {ids!r}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate scenario IDs in {ids!r}")
    return ids


def _utc(value: str | datetime) -> datetime:
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _weather_data(path: Path) -> tuple[str, str, datetime, datetime]:
    """Identify the station from the CSV and check its time coverage."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"Time", "TempF", "Humidity"}.issubset(rows.fieldnames or []):
            raise ValueError(f"Expected a recorded-weather CSV at {path}")
        first = None
        last = None
        stations = set()
        for row in rows:
            stamp = datetime.strptime(row["Time"], "%Y%m%d-%H%M").replace(tzinfo=timezone.utc)
            if last is not None and stamp <= last:
                raise ValueError(f"Weather timestamps are not strictly increasing in {path}")
            if first is None:
                first = stamp
            last = stamp
            station = (row.get("StationName") or "").strip().casefold()
            if station:
                stations.add(station)
    if first is None or last == first or len(stations) > 1:
        raise ValueError(f"Missing timestamps or ambiguous station in {path}")
    return next(iter(stations), ""), sha256(path.read_bytes()).hexdigest(), first, last


def _gin_field(text: str, key: str) -> str:
    values = re.findall(rf"^{re.escape(key)}\s*=\s*(.*?)\s*$", text, flags=re.MULTILINE)
    if len(values) != 1:
        raise ValueError(f"Expected exactly one {key} in the generated Gin config")
    return values[0].strip("'\"")


def _gin_assets(starter: Path, directory: Path, spec: dict, gin: str) -> Path:
    if re.search(r"^[ \t]*include\b", gin, flags=re.MULTILINE):
        raise ValueError("Generated Gin must keep asset bindings in config.gin")

    fields = [
        ("weather_csv_path", "local_weather_path",
         starter / "smart_buildings" / "weather" / spec["weather"]["weather_csv"]),
        ("floor_plan_filepath", "floor_plan_filepath", directory / "floor_plan.npy"),
        ("zone_map_filepath", "zone_map_filepath", directory / "zone_map.npy"),
    ]
    literals = list(_GIN_PATH_LITERAL.finditer(gin))
    for key, parameter, expected in fields:
        definitions = re.findall(rf"^{key}[ \t]*=", gin, flags=re.MULTILINE)
        paths = [match["path"] for match in literals if match["key"] == key]
        bindings = re.findall(
            rf"^(?:[ \t]+|[ \t]*[\w./]+\.){parameter}[ \t]*=[ \t]*([^#\r\n]+)", gin, flags=re.MULTILINE,
        )
        if len(definitions) != 1 or len(paths) != 1 or [binding.strip() for binding in bindings] != [f"%{key}"]:
            raise ValueError(f"Expected the generated Gin parameter {parameter} to use %{key} once")
        if "\\" in paths[0]:
            raise ValueError(f"Normalize the generated Gin paths before planning: {directory / 'config.gin'}")
        if (starter / paths[0]).resolve() != expected.resolve():
            raise ValueError(f"Gin {key} does not refer to the recorded asset {expected}")
        if not expected.is_file():
            raise FileNotFoundError(expected)
    return fields[0][2].resolve()


def normalize_generated_paths(starter: Path, scenario_dir: Path) -> bool:
    """Repair Windows separators in a generated Gin file's relative path literals.

    Run before planning so the manifest hashes the normalized config. Use a
    starter-relative output directory when running the upstream generator.
    """
    starter = starter.resolve()
    scenario_dir = scenario_dir.resolve()
    config = scenario_dir / "config.gin"
    shipped_root = (starter / "smart_buildings" / "training_scenarios").resolve()
    if config.resolve().is_relative_to(shipped_root):
        raise ValueError(f"The starter-kit scenario is read-only: {config}")

    def fix_path(match: re.Match) -> str:
        raw = match["path"]
        if "\\" not in raw:
            return match[0]
        if PureWindowsPath(raw).anchor:
            raise ValueError("Regenerate with --output-dir relative to the starter-kit directory")
        path = raw.replace("\\", "/")
        return f"{match['prefix']}{match['quote']}{path}{match['quote']}{match['suffix']}"

    original = config.read_bytes().decode("utf-8")
    normalized = _GIN_PATH_LITERAL.sub(fix_path, original)
    _gin_assets(starter, scenario_dir, _yaml(scenario_dir / "config.yaml"), normalized)
    if normalized == original:
        return False
    atomic_bytes(config, normalized.encode("utf-8"))
    return True


def _record(
    starter: Path,
    root: Path,
    scenario_id: str,
    weather_cache: dict[Path, tuple[str, str, datetime, datetime]],
) -> Scenario:
    building, weather = scenario_id.split("/")
    directory = root / building / weather
    spec = _yaml(directory / "config.yaml")
    if spec["name"] != scenario_id:
        raise ValueError(f"Scenario name in {directory / 'config.yaml'} differs from {scenario_id}")
    for filename in ("floor_plan.npy", "zone_map.npy"):
        with (directory / filename).open("rb") as file:
            if file.read(6) != b"\x93NUMPY":
                raise ValueError(f"Invalid NumPy array or Git LFS pointer: {directory / filename}")

    gin = (directory / "config.gin").read_text(encoding="utf-8")
    weather_path = _gin_assets(starter, directory, spec, gin)
    start = _utc(_gin_field(gin, "start_timestamp"))
    episode_days = int(_gin_field(gin, "num_days_in_episode"))
    step_seconds = int(_gin_field(gin, "time_step_sec"))
    sim = spec["simulation"]
    yaml_start = _utc(spec["weather"].get("start_timestamp") or sim["start_timestamp"])
    if (
        start != yaml_start or episode_days != sim["num_days_in_episode"] or step_seconds != sim["time_step_sec"]
    ):
        raise ValueError(f"Timing fields disagree between YAML and Gin for {scenario_id}")
    if (episode_days, step_seconds) != (30, 300):
        raise ValueError(f"Expected a 30-day episode at 5-minute steps for {scenario_id}")

    end = start + timedelta(days=episode_days)
    data_start = start.replace(minute=0, second=0, microsecond=0)
    data_end = end.replace(minute=0, second=0, microsecond=0)
    if data_end < end:
        data_end += _HOUR
    if weather_path not in weather_cache:
        weather_cache[weather_path] = _weather_data(weather_path)
    station, digest, available_start, available_end = weather_cache[weather_path]
    if not available_start <= data_start <= data_end <= available_end:
        raise ValueError(f"Weather recording does not cover the episode for {scenario_id}")
    source = weather_path.name
    if weather_path.is_relative_to(starter):
        source = weather_path.relative_to(starter).as_posix()
    return {
        "id": scenario_id,
        "directory": directory,
        "building": building,
        "weather": weather,
        "weather_source": source,
        "weather_path": weather_path,
        "weather_station": station,
        "weather_sha256": digest,
        "weather_start": start.isoformat(),
        "weather_end": end.isoformat(),
        "weather_data_start": data_start.isoformat(),
        "weather_data_end": data_end.isoformat(),
        "seed": spec["seed"],
        "steps": episode_days * 86400 // step_seconds,
    }


def validate_disjoint(development: list[Scenario], confirmation: list[Scenario]) -> None:
    """Require separate buildings and unshared source observations across splits."""
    buildings = {s["building"] for s in development} & {s["building"] for s in confirmation}
    if buildings:
        raise ValueError(f"Development/confirmation share buildings: {', '.join(sorted(buildings))}")
    for dev in development:
        for confirm in confirmation:
            station = dev["weather_station"]
            same_station = bool(station and station == confirm["weather_station"])
            same_recording = dev["weather_sha256"] == confirm["weather_sha256"]
            if not (same_station or same_recording):
                continue
            earliest_end = min(_utc(dev["weather_data_end"]), _utc(confirm["weather_data_end"]))
            latest_start = max(_utc(dev["weather_data_start"]), _utc(confirm["weather_data_start"]))
            if latest_start <= earliest_end:
                raise ValueError(f"Weather windows overlap: {dev['id']} and {confirm['id']}")


def load_scenarios(starter: Path, split_name: str, config: dict | None = None) -> list[Scenario]:
    """Read a named split and validate its assets, episode timing and provenance.

    Config can override development, confirmation, or pilot via explicit lists in
    ``splits`` and add custom split names. Use paths relative to the starter kit
    in ``scenarios_dir`` or provide an absolute path to a generated scenario tree.
    ``full`` always refers to the manifest in the official starter kit.
    """
    starter = starter.resolve()
    config = config or {}
    shipped = shipped_scenario_ids(starter)
    splits = {
        "pilot": list(_PILOT),
        "development": [item for item in shipped if item.split("/")[0] not in _CONFIRMATION_BUILDINGS],
        "confirmation": [item for item in shipped if item.split("/")[0] in _CONFIRMATION_BUILDINGS],
        **config.get("splits", {}),
        "full": shipped,
    }
    if split_name not in splits:
        raise ValueError(f"Unknown split {split_name!r}. Available splits: {', '.join(sorted(splits))}")

    shipped_root = starter / "smart_buildings" / "training_scenarios"
    generated_root = (starter / config.get("scenarios_dir", shipped_root)).resolve()
    shipped_set = set(shipped)
    weather_cache = {}

    def records(name: str) -> list[Scenario]:
        return [
            _record(starter, shipped_root if item in shipped_set else generated_root, item, weather_cache)
            for item in _check_ids(splits[name])
        ]

    selected = records(split_name)
    if split_name == "development":
        validate_disjoint(selected, records("confirmation"))
    elif split_name == "confirmation":
        validate_disjoint(records("development"), selected)
    return selected
