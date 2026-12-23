import csv
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import openpnm as op

from step11_baseline import BASE, DEST
from openpnm_project.diagnostics.reduced_step11 import (
    INPUTS, PREFIX, evaluate_saved_cluster_mass_balance, export_cluster_mass_balance, load_cluster_mass_balance,
)


class ArchivedOutput(unittest.TestCase):
    def test_default_and_missing_inputs(self):
        self.assertIsNone(evaluate_saved_cluster_mass_balance("missing"))
        with self.assertRaises(FileNotFoundError):
            evaluate_saved_cluster_mass_balance("missing",enabled=True)

    def test_reload_rejects_duplicate_missing_and_stale_vapor(self):
        workspace = set(op.Workspace())
        with tempfile.TemporaryDirectory(dir=DEST) as tmp:
            folder = Path(tmp)
            for name in INPUTS:
                shutil.copyfile(BASE/"diagnostics_2d/reference"/name,folder/name)
            with patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError):
                live = evaluate_saved_cluster_mass_balance(folder,enabled=True)
                paths = export_cluster_mass_balance(live,folder)
                summary,_ = load_cluster_mass_balance(folder)
                self.assertEqual(summary["active_nucleus_count"],30)
                source = paths["interfaces"].read_text(encoding="utf-8")
                with paths["interfaces"].open(encoding="utf-8",newline="") as f:
                    rows = list(csv.reader(f))
                rows[2] = rows[1]  # both zero: exact coverage must fail independently of signed total
                with paths["interfaces"].open("w",encoding="utf-8",newline="") as f:
                    csv.writer(f).writerows(rows)
                with self.assertRaisesRegex(ValueError,"duplicated"):
                    load_cluster_mass_balance(folder)
                paths["interfaces"].write_text(source,encoding="utf-8")
                vapor = folder/"reduced_physical_liquid_vapor_diagnostic.json"
                vapor.write_bytes(vapor.read_bytes()+b"\n")
                with self.assertRaisesRegex(ValueError,"complete accepted"):
                    evaluate_saved_cluster_mass_balance(folder,enabled=True)
        self.assertEqual(workspace,set(op.Workspace()))

