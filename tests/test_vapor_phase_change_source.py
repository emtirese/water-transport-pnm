"""Unit tests for the prescribed pore-wise vapor phase-change source."""

from __future__ import annotations

import unittest

import numpy as np
import openpnm as op

from openpnm_project.steps.vapor_diffusion import _run_openpnm_vapor_transport


class TestVaporPhaseChangeSource(unittest.TestCase):
    def _solve(self, phase_change_source: np.ndarray):
        pn = op.network.Cubic(shape=[1, 1, 3])
        air = op.phase.Phase(network=pn)
        air["throat.h2o_vapor_diffusive_conductance"] = np.ones(pn.Nt, dtype=float)
        return _run_openpnm_vapor_transport(
            pn,
            air,
            top_channel=np.array([2], dtype=int),
            bottom=np.array([0], dtype=int),
            channel_concentration=0.0,
            bottom_rates=np.array([1.0]),
            channel_boundary_model="dirichlet",
            channel_transfer_conductance_m3_per_s=np.zeros(pn.Np, dtype=float),
            phase_change_molar_source_mol_per_s=phase_change_source,
        )

    def test_condensation_source_removes_vapor_in_linear_balance(self):
        fd, concentration = self._solve(np.array([0.0, -0.25, 0.0]))

        self.assertAlmostEqual(float(concentration[2]), 0.0)
        self.assertAlmostEqual(abs(float(fd.rate(pores=[2]).sum())), 0.75)

    def test_evaporation_source_generates_vapor_in_linear_balance(self):
        fd, concentration = self._solve(np.array([0.0, 0.25, 0.0]))

        self.assertAlmostEqual(float(concentration[2]), 0.0)
        self.assertAlmostEqual(abs(float(fd.rate(pores=[2]).sum())), 1.25)

    def test_source_requires_one_finite_rate_per_pore(self):
        with self.assertRaisesRegex(ValueError, "exactly one molar rate per pore"):
            self._solve(np.array([0.0, 0.0]))
        with self.assertRaisesRegex(ValueError, "only finite values"):
            self._solve(np.array([0.0, np.nan, 0.0]))

    def test_source_cannot_overwrite_existing_channel_dirichlet_boundary(self):
        with self.assertRaisesRegex(ValueError, "rate or Dirichlet boundary condition"):
            self._solve(np.array([0.0, 0.0, -0.25]))

    def test_source_on_cl_rate_boundary_is_combined_with_the_neumann_flux(self):
        fd, _ = self._solve(np.array([-0.25, 0.0, 0.0]))

        self.assertAlmostEqual(abs(float(fd.rate(pores=[2]).sum())), 0.75)
