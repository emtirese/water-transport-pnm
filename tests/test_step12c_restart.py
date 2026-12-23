"""Restart authenticity and solver-free readback on the local 2D reference."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import openpnm as op

from step12c_baseline import DEST, REFERENCES, read, write
from openpnm_project.diagnostics import reduced_step12c as d


class Restart(unittest.TestCase):
    def test_exact_readback_and_invalid_origin_even_if_payload_is_rehashed(self):
        folder = REFERENCES["2d"]
        path = folder/d.FOLDER/"event_0001.json"
        with patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError):
            with d.reference_session(folder) as (inputs,root):
                payload = read(path)
                saved = d.load_checkpoint(path,inputs,root)
                self.assertEqual(d._digest(saved),payload["sha256"])
                with tempfile.TemporaryDirectory(dir=DEST) as scratch:
                    target = Path(scratch)/"event.json"
                    d.save_checkpoint(target,saved)
                    self.assertEqual(path.read_bytes(),target.read_bytes())
                    self.assertEqual(d._digest(d.load_checkpoint(target,inputs,root)),d._digest(saved))
                    saved["parent_digest"] = "0"*64
                    write(target,{"checkpoint":d._pack(saved),"sha256":d._digest(saved)})
                    with self.assertRaisesRegex(ValueError,"restart parent or sequence"):
                        d.load_checkpoint(target,inputs,root)

