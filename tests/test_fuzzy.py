"""Tests for the Type-1 Mamdani fuzzy adaptive scaler."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.control.fuzzy_adaptive import (
    FuzzyAdaptiveScaler,
    GaussianMF,
    ShoulderMF,
    TriangularMF,
)


def test_gaussian_mf_peaks_at_mean():
    mf = GaussianMF(mean=5.0, sigma=1.0)
    assert abs(mf(np.array([5.0]))[0] - 1.0) < 1e-9


def test_shoulder_mf_plateaus_at_boundary():
    left = ShoulderMF(core=0.1, sigma=0.1, side="left")
    right = ShoulderMF(core=0.8, sigma=0.1, side="right")
    assert left(np.array([0.0]))[0] == 1.0
    assert left(np.array([0.1]))[0] == 1.0
    assert left(np.array([0.3]))[0] < 0.2
    assert right(np.array([1.0]))[0] == 1.0
    assert right(np.array([0.8]))[0] == 1.0
    assert right(np.array([0.5]))[0] < 0.1


def test_triangular_mf_shape():
    mf = TriangularMF(0.0, 1.0, 2.0)
    assert mf(np.array([1.0]))[0] == 1.0
    assert mf(np.array([0.0]))[0] == 0.0
    assert mf(np.array([2.0]))[0] == 0.0


def test_rule_base_completeness_and_nominal_identity():
    scaler = FuzzyAdaptiveScaler(implication="mamdani", use_deadzone=True)
    assert len(scaler.rules) == 81  # full 3^4 rule coverage

    # Exact identity under nominal undisturbed conditions (zero degradation)
    ap, ai, ad = scaler.compute_corrections(
        payload_variation=0.0,
        turbulence_level=0.0,
        battery_state=1.0,
        error_dynamics=0.0,
    )
    assert ap == 1.0 and ai == 1.0 and ad == 1.0

    # Even without dead-zone guard, nominal rule outputs ~1.0 (not 0.81!)
    scaler_no_dz = FuzzyAdaptiveScaler(implication="mamdani", use_deadzone=False)
    ap2, ai2, ad2 = scaler_no_dz.compute_corrections(0.0, 0.0, 1.0, 0.0)
    assert abs(ap2 - 1.0) < 0.05
    assert abs(ai2 - 1.0) < 0.05
    assert abs(ad2 - 1.0) < 0.05


def test_fuzzy_scaler_outputs_in_range():
    scaler = FuzzyAdaptiveScaler()
    alpha_p, alpha_i, alpha_d = scaler.compute_corrections(
        payload_variation=15.0,
        turbulence_level=0.4,
        battery_state=0.7,
        error_dynamics=0.3,
    )
    for a in (alpha_p, alpha_i, alpha_d):
        assert 0.5 <= a <= 2.0


def test_fuzzy_scaler_nominal_correction_close_to_one():
    scaler = FuzzyAdaptiveScaler()
    alpha_p, alpha_i, alpha_d = scaler.compute_corrections(
        payload_variation=0.0,
        turbulence_level=0.0,
        battery_state=1.0,
        error_dynamics=0.05,
    )
    for a in (alpha_p, alpha_i, alpha_d):
        assert abs(a - 1.0) < 1e-6


def test_fuzzy_scaler_responds_monotonically_to_disturbances():
    scaler = FuzzyAdaptiveScaler()
    ap_nom, ai_nom, ad_nom = scaler.compute_corrections(0.0, 0.0, 1.0, 0.0)
    ap_heavy, ai_heavy, _ = scaler.compute_corrections(35.0, 0.0, 1.0, 0.2)
    _, _, ad_wind = scaler.compute_corrections(0.0, 0.8, 1.0, 0.3)
    ap_batt, ai_batt, _ = scaler.compute_corrections(0.0, 0.0, 0.2, 0.2)

    assert ap_heavy > ap_nom and ai_heavy > ai_nom
    assert ad_wind > ad_nom
    assert ap_batt > ap_nom and ai_batt > ai_nom


def test_fuzzy_scaler_apply_to_gains_and_gain_modifier():
    scaler = FuzzyAdaptiveScaler()
    gains = np.array([10.0, 0.2, 5.0, 6.0, 0.1, 2.0, 6.0, 0.1, 2.0, 4.0, 0.1, 1.5])
    out = scaler.apply_to_gains(gains, payload_variation=25.0)
    assert out.shape == (12,)
    assert np.all(out > 0)
    assert out[0] > gains[0]  # Kp boosted under payload
    assert out[1] > gains[1]  # Ki boosted via integral-time scheduling

    # Nominal gain_modifier preserves base gains identically
    gm_nom = scaler.make_gain_modifier(gains, payload_variation=0.0, turbulence_level=0.0, battery_state=1.0)
    assert np.allclose(gm_nom(0.5, np.zeros(12), np.array([0.2, 0, 0, 0]), np.zeros(4)), gains)
