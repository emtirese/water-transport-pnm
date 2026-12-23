import hashlib
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import openpnm as op

from step12ab_baseline import BASE, DEST, read, write
from openpnm_project.diagnostics.reduced_step11 import INPUTS, PREFIX as STEP11_PREFIX
from openpnm_project.diagnostics import reduced_step12ab as diag


class SavedInterval(unittest.TestCase):
    def test_reload_without_solver_or_advancement_and_stale_claim_rejection(self):
        projects = set(op.Workspace())
        source = BASE/"diagnostics_2d/reference"
        with tempfile.TemporaryDirectory(dir=DEST) as tmp:
            case = Path(tmp)
            for name in INPUTS:
                shutil.copyfile(source/name,case/name)
            for path in source.glob(f"{STEP11_PREFIX}_*"):
                shutil.copyfile(path,case/path.name)
            stage = case/diag.FOLDER
            shutil.copytree(source/diag.FOLDER,stage)
            with patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError), \
                 patch.object(diag,"advance_initial_liquid_once",side_effect=AssertionError):
                saved = diag.load_first_reference_event(case)
                self.assertEqual(saved["summary"]["physical_advancement_count"],1)
                self.assertEqual(saved["summary"]["unfinished_count"],29)
                pending = stage/f"{diag.PREFIX}_pending_events.json"
                ensemble = read(pending)
                event = next(e for e in ensemble["events"] if e["claims"])
                event["revision"] = saved["plan"]["event_revision"]
                write(pending,ensemble)
                summary = stage/f"{diag.PREFIX}_summary.json"
                data = read(summary)
                # Re-hash the tampered CSV-equivalent payload to exercise
                # semantic checking beyond the artifact byte ledger.
                data["files"][pending.name] = hashlib.sha256(pending.read_bytes()).hexdigest()
                write(summary,data)
                with self.assertRaisesRegex(ValueError,"claim coverage"):
                    diag.load_first_reference_event(case)
        self.assertEqual(set(op.Workspace()),projects)

    def test_missing_prerequisites(self):
        with self.assertRaises(FileNotFoundError):
            diag.load_first_reference_event(DEST/"missing_reference")

