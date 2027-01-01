"""Ensure that a scientific fit reports the family actually selected."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("pyAPEP/isofit.py", "pyAPEP_version_update/pyAPEP/isofit.py")
DATA = ROOT / "Usage & casestudies/Casestudy1_Activated_carbon.csv"


def load_source(path):
    spec = importlib.util.spec_from_file_location("isofit_under_test", ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Use one supported native deterministic solver to keep tests fast.
    module.method_list = ["Powell"]
    return module


class ModelLabelTests(unittest.TestCase):
    def setUp(self):
        values = np.genfromtxt(DATA, delimiter=",", skip_header=1)
        pairs = values[:, :2]  # released activated-carbon nitrogen measurements
        self.p, self.q = pairs[np.isfinite(pairs).all(axis=1)].T

    @staticmethod
    def dual_site(params, p):
        a, b, c, d = np.asarray(params, dtype=float)
        return a * b * p / (1 + b * p) + c * d * p / (1 + d * p)

    def assert_dual_label(self, source):
        m = load_source(source)
        model, params, label, error = m.best_isomodel(
            self.p, self.q, iso_par_nums=[4]
        )
        self.assertEqual(len(params), 4)
        np.testing.assert_allclose(model(self.p), self.dual_site(params, self.p))
        self.assertEqual(label, "Dual-site Langmuire")

    def test_main_four_parameter_model_has_its_own_label(self):
        self.assert_dual_label(SOURCES[0])

    def test_distribution_source_four_parameter_label(self):
        self.assert_dual_label(SOURCES[1])

    def test_three_parameter_label_matches_fitted_function(self):
        m = load_source(SOURCES[0])
        model, params, label, _ = m.best_isomodel(self.p, self.q, iso_par_nums=[3])
        self.assertEqual(len(params), 3)
        self.assertIn(label, ("Quadratic", "Sips"))
        selected = m.Quad if label == "Quadratic" else m.Sips
        np.testing.assert_allclose(model(self.p), selected(params, self.p))

    def test_explicit_model_names_unchanged(self):
        m = load_source(SOURCES[0])
        _, params, label, _ = m.best_isomodel(
            self.p, self.q, iso_par_nums=[4], iso_fun_index=[["User label"]]
        )
        self.assertEqual(len(params), 4)
        self.assertEqual(label, "User label")

    def test_custom_builtin_order_preserves_identity(self):
        m = load_source(SOURCES[0])
        _, params, label, _ = m.best_isomodel(
            self.p, self.q, iso_par_nums=[2], iso_fun_lists=[[m.Freu]]
        )
        self.assertEqual(len(params), 2)
        self.assertEqual(label, "Freundlich")

    def test_standard_two_parameter_family_remains_correct(self):
        m = load_source(SOURCES[0])
        model, params, label, _ = m.best_isomodel(self.p, self.q, iso_par_nums=[2])
        self.assertIn(label, ("Langmuir", "Freundlich"))
        selected = m.Lang if label == "Langmuir" else m.Freu
        np.testing.assert_allclose(model(self.p), selected(params, self.p))
