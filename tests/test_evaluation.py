"""Phase 12 unit and integration tests for benchmarking, statistics, paired improvements, ablations, and artifacts."""

from __future__ import annotations

import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app import create_app
from traffic_streamliner.config import ConfigError, load_config
from traffic_streamliner.core.models import PhasePlanType, SchedulingAlgorithm
from traffic_streamliner.evaluation.plots import generate_benchmark_plots
from traffic_streamliner.evaluation.runner import (
    BenchmarkConfig,
    BenchmarkRunner,
    load_benchmark_config,
)
from traffic_streamliner.evaluation.statistics import paired_comparison, summarize_samples
from traffic_streamliner.simulation.arrivals import ArrivalScenario
from traffic_streamliner.simulation.network_arrivals import NetworkScenario


class TestEvaluationStatisticsAndRunner(unittest.TestCase):
    """Verify statistical rigor, identical-trace parity, ablations, and file exports."""

    def test_statistics_distinguishes_none_from_zero_and_handles_zero_baseline(self) -> None:
        # None values must be excluded cleanly, never treated as 0.0
        s = summarize_samples([None, 10.0, 20.0, None])
        self.assertEqual(s.total_n, 4)
        self.assertEqual(s.available_n, 2)
        self.assertAlmostEqual(s.mean, 15.0, places=5)
        self.assertIsNotNone(s.ci95_halfwidth)
        self.assertIn("small seed count", s.ci_note.lower())

        all_none = summarize_samples([None, None])
        self.assertEqual(all_none.available_n, 0)
        self.assertIsNone(all_none.mean)
        self.assertIsNone(all_none.std)

        # Genuine zeros yield mean=0.0, and paired comparison vs zero baseline omits division by zero
        zeros = summarize_samples([0.0, 0.0, 0.0])
        self.assertEqual(zeros.available_n, 3)
        self.assertEqual(zeros.mean, 0.0)
        p_zero_base = paired_comparison(
            {42: 0.0, 101: 0.0},
            {42: 0.0, 101: 0.0},
            lower_is_better=True,
        )
        self.assertIsNone(p_zero_base.pct_improvement_vs_baseline)
        self.assertIn("zero", p_zero_base.validity_note.lower())

        p_valid = paired_comparison(
            {42: 15.0, 101: 25.0},
            {42: 20.0, 101: 30.0},
            lower_is_better=True,
        )
        self.assertEqual(p_valid.paired_n, 2)
        self.assertAlmostEqual(p_valid.mean_diff, -5.0, places=5)
        self.assertAlmostEqual(p_valid.pct_improvement_vs_baseline, 20.0, places=3)

    def test_load_benchmark_config_and_mini_benchmark_with_ablations_and_plots(self) -> None:
        app_cfg = load_config(PROJECT_ROOT / "configs" / "default_config.yaml")
        default_bench = load_benchmark_config(PROJECT_ROOT / "configs" / "benchmark_config.yaml")
        self.assertEqual(list(default_bench.seeds), [42, 101, 2026])

        # Fast 2-seed 30s multi-scenario test verifying exact runner -> CSV/JSON -> PNG plot pipeline
        mini_cfg = BenchmarkConfig(
            duration_sec=30.0,
            tick_dt_sec=0.5,
            adaptive_decision_interval_sec=1.0,
            phase_plan=PhasePlanType.FOUR_APPROACH,
            through_probability=0.70,
            seeds=(42, 101),
            single_scenarios=(ArrivalScenario.BALANCED, ArrivalScenario.LOW_DENSITY_STARVATION),
            multi_scenarios=(NetworkScenario.BALANCED, NetworkScenario.SPILLBACK),
            core_algorithms=(
                SchedulingAlgorithm.FIXED_TIME,
                SchedulingAlgorithm.FCFS,
                SchedulingAlgorithm.ROUND_ROBIN,
                SchedulingAlgorithm.PRIORITY,
                SchedulingAlgorithm.HYBRID,
            ),
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bench_out"
            runner = BenchmarkRunner(app_cfg, mini_cfg)
            bundle = runner.run_all(output_dir=out_dir)

            self.assertTrue(bundle["all_conservation_verified"])
            # Single: 2 scenarios * 2 seeds * 7 variants = 28; Multi: 2 * 2 * 10 = 40 -> 68 total runs
            self.assertEqual(bundle["total_runs"], 68)

            # Identical trace hashes across all variants per (mode, scenario, seed)
            grouped_hashes = {}
            for r in bundle["raw_runs"]:
                key = (r["mode"], r["scenario"], r["seed"])
                grouped_hashes.setdefault(key, set()).add(r["arrival_trace_hash"])
            for key, hashes in grouped_hashes.items():
                self.assertEqual(len(hashes), 1, f"Trace hash mismatch for {key}")

            # Verify CSV/JSON files created and non-empty
            for fname in (
                "raw_runs.csv",
                "raw_runs.json",
                "aggregated_summary.csv",
                "aggregated_summary.json",
                "ablation_summary.csv",
                "ablation_summary.json",
                "benchmark_summary.json",
            ):
                p = out_dir / fname
                self.assertTrue(p.is_file(), f"Missing benchmark artifact: {fname}")
                self.assertGreater(p.stat().st_size, 100)

            with (out_dir / "raw_runs.csv").open("r", encoding="utf-8") as fh:
                csv_rows = list(csv.DictReader(fh))
                self.assertEqual(len(csv_rows), 68)

            plots = generate_benchmark_plots(bundle, out_dir / "plots")
            self.assertGreaterEqual(len(plots), 4)
            for pp in plots:
                self.assertTrue(pp.is_file())
                self.assertGreater(pp.stat().st_size, 1000)

    def test_api_latest_benchmark_endpoint_handles_missing_and_present_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(db_path=Path(tmp) / "t.db", testing=True)
            app.extensions["project_root"] = Path(tmp)
            try:
                client = app.test_client()
                res = client.get("/api/v1/benchmarks/latest")
                self.assertEqual(res.status_code, 200)
                data = res.get_json()
                self.assertFalse(data["available"])

                # Verify real generated benchmark bundle loads cleanly when present
                bench_dir = Path(tmp) / "data" / "benchmarks" / "phase12"
                bench_dir.mkdir(parents=True, exist_ok=True)
                (bench_dir / "benchmark_summary.json").write_text(
                    json.dumps(
                        {
                            "generated_at_utc": "2026-12-25T00:00:00Z",
                            "benchmark_config": {"seeds": [42], "duration_sec": 30.0},
                            "total_runs": 1,
                            "all_conservation_verified": True,
                            "aggregated_summary": [],
                            "ablation_summary": [],
                        }
                    ),
                    encoding="utf-8",
                )
                res_ok = client.get("/api/v1/benchmarks/latest")
                self.assertEqual(res_ok.status_code, 200)
                self.assertTrue(res_ok.get_json()["available"])
                self.assertEqual(res_ok.get_json()["total_runs"], 1)
            finally:
                app.extensions["session_manager"].shutdown()

    def test_benchmark_config_validation_rejects_bad_inputs(self) -> None:
        bad_payloads = [
            "duration_sec: 0\nseeds: [42]\n",
            "duration_sec: true\nseeds: [42]\n",
            "duration_sec: 60\ntick_dt_sec: 120\nseeds: [42]\n",
            "duration_sec: 60\nthrough_probability: 1.5\nseeds: [42]\n",
            "duration_sec: 60\nseeds: [42, 42]\n",
            "duration_sec: 60\nseeds: [true]\n",
            "duration_sec: 60\nseeds: [42]\nsingle_scenarios: [balanced, balanced]\n",
            "duration_sec: 60\nseeds: [42]\nmulti_scenarios: [nonexistent_scenario]\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, yml in enumerate(bad_payloads):
                p = Path(tmp) / f"bad_{idx}.yaml"
                p.write_text(yml, encoding="utf-8")
                with self.assertRaises(ConfigError, msg=f"Payload #{idx} should fail"):
                    load_benchmark_config(p)

    def test_independent_threshold_violation_and_provenance(self) -> None:
        app_cfg = load_config(PROJECT_ROOT / "configs" / "default_config.yaml")
        # Use a short 20s threshold in a test copy so 60s runs cross threshold quickly
        fast_starv_cfg = replace(
            app_cfg,
            starvation=replace(app_cfg.starvation, max_wait_sec=20.0),
        )
        cfg = BenchmarkConfig(
            duration_sec=60.0,
            tick_dt_sec=1.0,
            adaptive_decision_interval_sec=2.0,
            phase_plan=PhasePlanType.FOUR_APPROACH,
            through_probability=0.70,
            seeds=(42,),
            single_scenarios=(ArrivalScenario.OVERSATURATED,),
            multi_scenarios=(NetworkScenario.SPILLBACK,),
            core_algorithms=(SchedulingAlgorithm.FIXED_TIME, SchedulingAlgorithm.HYBRID),
        )
        bundle = BenchmarkRunner(fast_starv_cfg, cfg).run_all()
        prov = bundle["provenance"]
        self.assertIn("effective_config", prov)
        self.assertIn("pcu_weights", prov["effective_config"]["density"])
        self.assertIn("topology", prov)
        self.assertIn("physical_constraints_hashes", prov)
        self.assertEqual(set(prov["physical_constraints_hashes"].keys()), {"single_intersection", "multi_intersection"})
        self.assertIn("trace_hashes", prov)

        off_runs = [
            r for r in bundle["raw_runs"]
            if r["variant_id"] == "ablation_hybrid_starvation_off"
        ]
        self.assertEqual(len(off_runs), 1)
        self.assertEqual(off_runs[0]["starvation_event_count"], 0)
        self.assertGreater(off_runs[0]["vehicles_exceeding_max_wait"], 0)
        self.assertGreater(off_runs[0]["pct_vehicles_exceeding_max_wait"], 0.0)

    def test_benchmark_config_validation_on_direct_construction_and_cli_overrides(self) -> None:
        from dataclasses import replace as dc_replace
        import scripts.run_benchmark as cli_runner

        valid = BenchmarkConfig(
            duration_sec=30.0,
            tick_dt_sec=0.5,
            adaptive_decision_interval_sec=1.0,
            phase_plan=PhasePlanType.FOUR_APPROACH,
            through_probability=0.7,
            seeds=(42, 101),
            single_scenarios=(ArrivalScenario.BALANCED,),
            multi_scenarios=(NetworkScenario.BALANCED,),
            core_algorithms=(SchedulingAlgorithm.FIXED_TIME,),
        )
        # Direct construction or replace() must validate duplicate seeds and bad durations
        with self.assertRaises(ConfigError):
            BenchmarkConfig(
                duration_sec=30.0,
                tick_dt_sec=0.5,
                adaptive_decision_interval_sec=1.0,
                phase_plan=PhasePlanType.FOUR_APPROACH,
                through_probability=0.7,
                seeds=(42, 42),
                single_scenarios=(ArrivalScenario.BALANCED,),
                multi_scenarios=(NetworkScenario.BALANCED,),
                core_algorithms=(SchedulingAlgorithm.FIXED_TIME,),
            )
        with self.assertRaises(ConfigError):
            dc_replace(valid, duration_sec=0.0)
        with self.assertRaises(ConfigError):
            dc_replace(valid, duration_sec=float("nan"))

        # CLI overrides with duplicate seeds or invalid duration must fail cleanly with exit code 1
        self.assertEqual(cli_runner.main(["--seeds", "42", "42"]), 1)
        self.assertEqual(cli_runner.main(["--duration", "0"]), 1)


if __name__ == "__main__":
    unittest.main()
