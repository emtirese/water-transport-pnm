"""Naming-only checks: saved data/figures, with all simulation entry points blocked."""
from contextlib import ExitStack
import csv
import hashlib
import json
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import openpnm as op

from openpnm_project.diagnostics import bpp_microgroove_g2b_case_labels as labels
from openpnm_project.diagnostics.bpp_microgroove_g2b_case_names import (
    CASE_DEFINITIONS, CASES, CANONICAL_CASE_IDS, canonical_case_id, legacy_case_id, canonical_results,
)
from openpnm_project.plotting.bpp_microgroove_g2b import FIGURES, plot_g2b


class TestG2bCaseLabels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack=ExitStack();cls.addClassCleanup(cls.stack.close)
        cls.blocked=[]
        for target in (
            "openpnm.algorithms.FickianDiffusion.run", "openpnm.algorithms.FourierConduction.run",
            "openpnm.algorithms.InvasionPercolation.run", "openpnm.algorithms.StokesFlow.run",
            "openpnm_project.geometry.bpp_microgrooves.build_paired_microgroove_geometry",
            "openpnm_project.geometry.bpp_microgrooves.add_bpp_microgrooves",
            "openpnm_project.geometry.bpp_microgroove_transport_properties.build_transport_pair",
            "openpnm_project.geometry.bpp_microgroove_transport_properties.refresh_transport_properties",
            "openpnm_project.geometry.bpp_microgroove_transport_properties.prepare_algorithms",
            "openpnm_project.diagnostics.bpp_microgroove_g2b.run_experiment",
            "openpnm_project.diagnostics.bpp_microgroove_g2b.build_transport_pair",
            "openpnm_project.diagnostics.bpp_microgroove_g2b.refresh_transport_properties",
            "openpnm_project.steps.vapor_diffusion.solve_vapor_diffusion",
        ):
            cls.blocked.append(cls.stack.enter_context(patch(target,side_effect=AssertionError("Forbidden simulation in naming-only task: "+target))))
        cls.before=labels.original_file_hashes()
        cls.out=labels.ROOT/"tmp"/"g2b_case_labels_tests"/uuid4().hex
        cls.result=labels.relabel_saved_g2b(output_dir=cls.out)
        cls.experiment=cls.result["experiment"]
        def cleanup():
            for p in cls.out.iterdir():p.unlink()
            cls.out.rmdir()
        cls.addClassCleanup(cleanup)

    def test_all_five_ids_and_correct_aliases(self):
        self.assertEqual(tuple(self.experiment["results"]),CANONICAL_CASE_IDS)
        self.assertEqual(CASES,(("V0_Flat",None),("V1_Blocked",0.),("V2_Open25",.25),("V3_Open50",.5),("V4_Open100",1.)))
        for canonical,legacy,fraction,geometry in CASE_DEFINITIONS:
            self.assertEqual(canonical_case_id(legacy),canonical)
            self.assertEqual(canonical_case_id(canonical),canonical)
            self.assertEqual(legacy_case_id(canonical),legacy)
            row=next(r for r in self.experiment["case_mapping"] if r["canonical_case_id"]==canonical)
            self.assertEqual(row["gas_open_fraction"],fraction);self.assertEqual(row["geometry_type"],geometry)
        self.assertIsNone(self.experiment["case_mapping"][0]["gas_open_fraction"])
        self.assertEqual(self.experiment["case_mapping"][0]["gas_open_fraction_status"],"NOT_APPLICABLE")
        self.assertTrue(all(r["gas_open_fraction_status"]=="ASSUMED" for r in self.experiment["case_mapping"][1:]))

    def test_saved_arrays_exactly_unchanged_and_aliases_read_same_file(self):
        for canonical,legacy,_,_ in CASE_DEFINITIONS:
            a=labels.load_saved_g2b_case(canonical);b=labels.load_saved_g2b_case(legacy)
            self.assertEqual(labels.load_saved_g2b_csv_case(canonical),labels.load_saved_g2b_csv_case(legacy))
            self.assertEqual(a["source_result_file"],legacy+"_vapor_solution.npz")
            with np.load(labels.SOURCE/a["source_result_file"],allow_pickle=False) as old:
                for key in a["arrays"]:
                    np.testing.assert_array_equal(a["arrays"][key],old[key])
                    np.testing.assert_array_equal(a["arrays"][key],b["arrays"][key])
                original_summary=json.loads(str(old["metadata_json"]))["summary"]
            for key,value in original_summary.items():
                if key!="case":self.assertEqual(a["summary"][key],value)
        self.assertFalse(list(self.out.glob("*.npz")))

    def test_csv_cells_preserve_exact_numerical_strings(self):
        for new in self.out.glob("*_canonical.csv"):
            old=labels.SOURCE/new.name.replace("_canonical.csv",".csv")
            with old.open(encoding="utf-8",newline="") as stream:before=list(csv.DictReader(stream))
            with new.open(encoding="utf-8",newline="") as stream:after=list(csv.DictReader(stream))
            self.assertEqual(len(before),len(after))
            for a,b in zip(before,after):
                for key,value in a.items():
                    if key!="case":self.assertEqual(b[key],value)
                self.assertEqual(b["case"],canonical_case_id(a["case"]) if a["case"] in (r[1] for r in CASE_DEFINITIONS) else a["case"])

    def test_original_verification_and_pass_fail_flags_not_changed(self):
        old=json.loads((labels.SOURCE/"g2b_verification.json").read_text(encoding="utf-8"))
        new=json.loads((self.out/"g2b_verification_canonical.json").read_text(encoding="utf-8"))
        self.assertEqual(new,labels._relabel(old))
        self.assertEqual(new["status"],old["status"])
        self.assertEqual(new["G2B_VAPOR_SOLVE_VALIDATED"],old["G2B_VAPOR_SOLVE_VALIDATED"])
        self.assertEqual(labels._relabel({"status":"FAIL","G2B_VAPOR_SOLVE_VALIDATED":False}),{"status":"FAIL","G2B_VAPOR_SOLVE_VALIDATED":False})

    def test_original_files_g1_main_notebook_and_production_unchanged(self):
        self.assertEqual(self.before,labels.original_file_hashes())
        self.assertEqual(self.result["integrity"]["changed_source_files"],[])
        self.assertTrue(any("g1_3" in p for p in self.before))
        self.assertTrue(any(p.endswith("structured_openpnm_workflow.ipynb") for p in self.before))

    def test_no_solver_geometry_or_property_refresh_executed(self):
        for mocked in self.blocked:mocked.assert_not_called()
        self.assertFalse(self.result["integrity"]["simulation_executed"])

    def test_g1_names_rejected_as_g2b_aliases(self):
        for name in ("A_flat","B0_blocked","B1_ideal","B2_interface_0.25","B2_interface_1","B2_interface_4"):
            with self.assertRaises(ValueError):canonical_case_id(name)

    def test_new_figures_reports_and_metadata_use_standardized_ids(self):
        self.assertEqual([p.name for p in self.result["figures"]],list(FIGURES))
        for p in self.result["figures"]:
            self.assertEqual(p.read_bytes()[:8],b"\x89PNG\r\n\x1a\n")
        report=(self.out/"g2b_case_labels_report.md").read_text(encoding="utf-8")
        for name in CANONICAL_CASE_IDS:self.assertIn(name,report)
        self.assertIn("V3_Open50 is the primary",report)
        mapping=json.loads((self.out/"case_name_mapping.json").read_text(encoding="utf-8"))
        self.assertEqual(mapping["primary_grooved_reference"],"V3_Open50")
        meta=json.loads((self.out/"g2b_case_summary_metadata_canonical.json").read_text(encoding="utf-8"))
        self.assertEqual(tuple(meta),CANONICAL_CASE_IDS)

    def test_plotting_preserves_arrays_and_accepts_legacy_result_keys(self):
        original={r[1]:self.experiment["results"][r[0]] for r in CASE_DEFINITIONS}
        self.assertEqual(tuple(canonical_results(original)),CANONICAL_CASE_IDS)
        for key,value in canonical_results(original).items():self.assertIs(value,self.experiment["results"][key])
        # Inspect figure text without writing a second set or retaining figures.
        from matplotlib import pyplot as plt
        texts=[]
        def capture(fig,path):
            texts.extend(t.get_text() for t in fig.findobj() if hasattr(t,"get_text"))
            plt.close(fig)
        before={f"{name}/{key}":hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
                for name,r in self.experiment["results"].items() for key,v in r["arrays"].items()}
        with patch("openpnm_project.plotting.bpp_microgroove_g2b._save",capture):
            plot_g2b({**self.experiment,"results":original},self.out)
        for name in CANONICAL_CASE_IDS:self.assertTrue(any(name in text for text in texts))
        self.assertTrue(any("V3_Open50" in text and "primary" in text for text in texts))
        self.assertEqual(before,{f"{name}/{key}":hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
                for name,r in self.experiment["results"].items() for key,v in r["arrays"].items()})

    def test_missing_saved_data_fails_without_simulation(self):
        with self.assertRaises(FileNotFoundError):labels.load_saved_g2b_case("V0_Flat",self.out)
        with self.assertRaises(ValueError):labels.relabel_saved_g2b(output_dir=labels.SOURCE)


if __name__=="__main__":unittest.main()
