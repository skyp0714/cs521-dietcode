import json
from pathlib import Path
import tempfile
import unittest

from scripts.validate_a100_kernels import summarize


class ValidationSummaryTests(unittest.TestCase):
    def test_candidates_must_pass_every_shape_to_be_ranked(self):
        header = {"kind": "header", "workloads": ["gemm", "bmm"], "num_configs": 4}

        def row(name, shape, latency=None, default=False):
            data = {"config_name": name, "workload": shape, "config": {"name": name},
                    "is_default": default, "ok": latency is not None}
            if latency is None:
                data["error_type"] = "IncorrectResult"
            else:
                data["kernel_us_median"] = latency
            return data

        rows = [row("default", "gemm", 12, default=True), row("default", "bmm", 8, default=True),
                row("expanded", "gemm", 6), row("expanded", "bmm", 10),
                row("incorrect", "gemm", 2), row("incorrect", "bmm"),
                row("incomplete", "gemm", 1)]
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "partial.jsonl"
            data.write_text("\n".join(json.dumps(r) for r in [header, *rows]) + "\n")
            summary = summarize(data)
        self.assertEqual(set(summary["validated_configs"]), {"default", "expanded"})
        self.assertEqual(summary["expected_pairs"], 8)
        self.assertEqual(summary["attempted_pairs"], 7)
        self.assertEqual(summary["failures"], {"IncorrectResult": 1})
        gemm, bmm = summary["comparisons"]
        self.assertEqual(gemm["best"]["config_name"], "expanded")
        self.assertEqual(gemm["speedup"], 2.0)
        self.assertEqual(bmm["best"]["config_name"], "default")
