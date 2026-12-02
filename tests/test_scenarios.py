from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research_lab.scenarios import (
    load_scenarios, normalize_generated_paths, shipped_scenario_ids, validate_disjoint,
)


STARTER = Path(__file__).resolve().parents[1] / "starter-kit"


class ScenarioTests(unittest.TestCase):
    def test_shipped_pairs_are_partitioned_and_backed_by_local_assets(self):
        full = load_scenarios(STARTER, "full")
        dev = load_scenarios(STARTER, "development")
        confirm = load_scenarios(STARTER, "confirmation")
        pilot = load_scenarios(STARTER, "pilot")

        self.assertEqual(len(full), 30)
        self.assertEqual([row["id"] for row in full], shipped_scenario_ids(STARTER))
        self.assertEqual((len(dev), len(confirm)), (20, 10))
        self.assertEqual({row["id"] for row in dev + confirm}, {row["id"] for row in full})
        self.assertEqual(pilot[0]["id"], "building_train_1/atlanta_2")
        self.assertLessEqual({row["id"] for row in pilot}, {row["id"] for row in dev})
        self.assertTrue(all(row["steps"] == 8640 for row in full))
        validate_disjoint(dev, confirm)

    def test_rejects_duplicate_and_unsafe_ids(self):
        pair = "building_train_1/atlanta_2"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_scenarios(STARTER, "custom", {"splits": {"custom": [pair, pair]}})
        with self.assertRaisesRegex(ValueError, "Invalid"):
            load_scenarios(STARTER, "custom", {"splits": {"custom": ["../atlanta_2"]}})

    def test_rejects_partial_overlap_at_the_source_even_with_different_ids(self):
        dev = {
            "id": "b01/weather_1",
            "building": "b01",
            "weather_station": "same-station",
            "weather_sha256": "recording_1",
            "weather_data_start": "2023-01-01T00:00:00+00:00",
            "weather_data_end": "2023-01-31T00:00:00+00:00",
        }
        confirm = {
            **dev,
            "id": "b02/weather_2",
            "building": "b02",
            "weather_sha256": "recording_2",
            "weather_data_start": "2023-01-30T00:00:00+00:00",
            "weather_data_end": "2023-03-01T00:00:00+00:00",
        }
        with self.assertRaisesRegex(ValueError, "Weather windows overlap"):
            validate_disjoint([dev], [confirm])
        with self.assertRaisesRegex(ValueError, "Weather windows overlap"):
            validate_disjoint([dev], [{**confirm, "weather_data_start": dev["weather_data_end"]}])
        validate_disjoint([dev], [{**confirm, "weather_data_start": "2023-01-31T01:00:00+00:00"}])

    def test_rejects_same_building_even_with_different_weather(self):
        with self.assertRaisesRegex(ValueError, "share buildings"):
            validate_disjoint([{"building": "b01"}], [{"building": "b01"}])

    def test_repairs_only_generated_path_literals_and_preserves_crlf(self):
        with TemporaryDirectory() as root:
            starter, scenario, config = self._generated_fixture(Path(root))
            gin = scenario / "config.gin"
            original = gin.read_bytes()
            with self.assertRaisesRegex(ValueError, "Normalize the generated Gin paths"):
                load_scenarios(starter, "custom", config)
            self.assertTrue(normalize_generated_paths(starter, scenario))
            normalized = gin.read_bytes()
            self.assertNotEqual(normalized, original)
            self.assertEqual(normalized.count(b"\r\n"), original.count(b"\r\n"))
            self.assertIn(b'label = "unmodified\\value"', normalized)
            self.assertIn(b'zone_map_filepath = "../generated/b01/weather_1/zone_map.npy"', normalized)
            self.assertFalse(normalize_generated_paths(starter, scenario))
            self.assertEqual(load_scenarios(starter, "custom", config)[0]["directory"], scenario)

    def test_rejects_generated_gin_if_it_uses_another_array(self):
        with TemporaryDirectory() as root:
            starter, scenario, config = self._generated_fixture(Path(root))
            gin = scenario / "config.gin"
            normalize_generated_paths(starter, scenario)
            valid = gin.read_bytes()
            for asset in (b"floor_plan.npy", b"zone_map.npy"):
                with self.subTest(asset=asset):
                    other = scenario / ("other_" + asset.decode("utf-8"))
                    other.write_bytes((scenario / asset.decode("utf-8")).read_bytes())
                    modified = valid.replace(asset, b"other_" + asset)
                    gin.write_bytes(modified)
                    with self.assertRaisesRegex(ValueError, "does not refer to the recorded asset"):
                        load_scenarios(starter, "custom", config)
                    with self.assertRaisesRegex(ValueError, "does not refer to the recorded asset"):
                        normalize_generated_paths(starter, scenario)
                    self.assertEqual(gin.read_bytes(), modified)

    def test_rejects_alternate_array_binding(self):
        with TemporaryDirectory() as root:
            starter, scenario, config = self._generated_fixture(Path(root))
            gin = scenario / "config.gin"
            normalize_generated_paths(starter, scenario)
            override = b'sim/FloorPlanBasedBuilding.floor_plan_filepath = "elsewhere.npy"\r\n'
            gin.write_bytes(gin.read_bytes() + override)
            with self.assertRaisesRegex(ValueError, "Expected the generated Gin parameter floor_plan_filepath"):
                load_scenarios(starter, "custom", config)

    def test_normalizer_refuses_shipped_config(self):
        directory = STARTER / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
        with self.assertRaisesRegex(ValueError, "starter-kit scenario is read-only"):
            normalize_generated_paths(STARTER, directory)

    def _generated_fixture(self, root):
        starter = root / "starter-kit"
        smart_buildings = starter / "smart_buildings"
        weather_csv = smart_buildings / "weather" / "csv" / "example.csv"
        weather_csv.parent.mkdir(parents=True)
        weather_csv.write_text(
            "Time,TempF,Humidity\n20230101-0000,41,65\n20231231-2300,39,50\n", encoding="utf-8",
        )
        (smart_buildings / "training_set.yaml").write_text(
            "scenarios:\n- building: building_train_1\n  weather: atlanta_2\n", encoding="utf-8",
        )
        scenario = root / "generated" / "b01" / "weather_1"
        scenario.mkdir(parents=True)
        (scenario / "config.yaml").write_text(
            "name: b01/weather_1\n"
            "seed: 0\n"
            "simulation:\n  start_timestamp: 2023-01-01 06:00\n  num_days_in_episode: 30\n  time_step_sec: 300\n"
            "weather:\n  weather_csv: csv/example.csv\n  start_timestamp: 2023-01-01 06:00\n",
            encoding="utf-8",
        )
        gin = r'''weather_csv_path = 'smart_buildings\weather\csv\example.csv'
sim/ReplayWeatherController:
  local_weather_path = %weather_csv_path
floor_plan_filepath = "..\generated\b01\weather_1\floor_plan.npy"
zone_map_filepath = "..\generated\b01\weather_1\zone_map.npy"
sim/FloorPlanBasedBuilding:
  floor_plan_filepath = %floor_plan_filepath
  zone_map_filepath = %zone_map_filepath
metrics_path = "..\generated\b01\weather_1\metrics"
label = "unmodified\value"
start_timestamp = '2023-01-01 06:00'
num_days_in_episode = 30
time_step_sec = 300
'''
        (scenario / "config.gin").write_bytes(gin.replace("\n", "\r\n").encode("utf-8"))
        for name in ("floor_plan.npy", "zone_map.npy"):
            (scenario / name).write_bytes(b"\x93NUMPY")
        config = {"scenarios_dir": "../generated", "splits": {"custom": ["b01/weather_1"]}}
        return starter, scenario, config
