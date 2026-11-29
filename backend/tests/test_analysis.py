from types import SimpleNamespace

import numpy as np
import pandas as pd

import main


def test_normalize_columns_handles_punctuation_variants_and_duplicate_aliases():
    frame = pd.DataFrame({
        "Temp (°C)": [1, 2],
        "temperature": [10, 20],  # canonical name wins over the earlier alias
        "Vibration [mm/s]": [3, 4],
        "Electrical-Current (A)": [5, 6],
        "Motor RPM": [7, 8],
    })

    cleaned = main.normalize_columns(frame)

    assert list(cleaned.columns) == main.SENSOR_COLUMNS
    assert cleaned["temperature"].tolist() == [10, 20]
    assert cleaned["vibration"].tolist() == [3, 4]
    assert cleaned["current"].tolist() == [5, 6]
    assert cleaned["rpm"].tolist() == [7, 8]


def test_psi_uses_reference_quantile_bins_and_handles_constant_reference():
    reference = np.arange(100, dtype=float)
    shifted = reference + 1000

    score = main.psi(reference, shifted)

    assert np.isfinite(score)
    assert score > 0.25
    assert main.psi(np.ones(20), np.ones(10)) == 0.0
    assert np.isfinite(main.psi(np.ones(20), np.arange(10, dtype=float)))
    assert main.psi([np.nan, 1, 2], [np.inf, 1, 2]) == 0.0
    assert main.psi([np.nan], [1]) == 0.0


def test_benjamini_hochberg_adjustment_preserves_order_and_caps_values():
    actual = main.benjamini_hochberg([0.01, 0.02, 0.2, 0.8])

    np.testing.assert_allclose(actual, [0.04, 0.04, 0.2666666667, 0.8])


def test_analyze_uses_adjusted_ks_values_for_drift(monkeypatch):
    p_values = iter([0.01, 0.02, 0.2, 0.8])

    def fake_ks(*_args, **_kwargs):
        return SimpleNamespace(statistic=0.1, pvalue=next(p_values))

    monkeypatch.setattr(main, "ks_2samp", fake_ks)
    frame = pd.DataFrame({column: np.tile(np.arange(20, dtype=float), 2) for column in main.SENSOR_COLUMNS})

    result = main.analyze(frame)

    assert result["ks_correction"].startswith("Benjamini-Hochberg")
    assert result["features"]["temperature"]["ks_adjusted_p_value"] == 0.04
    assert result["features"]["temperature"]["ks_drift"] is True
    assert result["features"]["vibration"]["ks_adjusted_p_value"] == 0.04
    assert result["features"]["current"]["ks_drift"] is False
    assert result["affected_features"] == ["temperature", "vibration"]

