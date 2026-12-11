"""Unit and smoke tests for edmonton_analysis."""

from pathlib import Path

import numpy as np
import xarray as xr

from edmonton_analysis.config import EdmontonConfig
from edmonton_analysis.run_pipeline import derive_wind_and_snow, extract_edmonton_point
from edmonton_analysis.stats_and_report import compute_ensemble_summary, generate_report


def _make_synthetic_dataset(with_ensemble: bool = False) -> xr.Dataset:
    lats = np.array([53.0, 54.0])
    lons = np.array([246.0, 247.0])
    leads = np.arange(12) * 6
    shape = (4, 12, 2, 2) if with_ensemble else (12, 2, 2)
    dims = ("ensemble", "lead_time", "lat", "lon") if with_ensemble else ("lead_time", "lat", "lon")

    rng = np.random.default_rng(42)
    coords = {"lead_time": leads, "lat": lats, "lon": lons}
    if with_ensemble:
        coords["ensemble"] = np.arange(4)

    return xr.Dataset(
        {
            "u10m": (dims, rng.normal(8.0, 2.0, size=shape)),
            "v10m": (dims, rng.normal(4.0, 2.0, size=shape)),
            "t2m": (dims, rng.uniform(260.0, 272.0, size=shape)),
            "tp": (dims, rng.uniform(0.0, 0.003, size=shape)),
        },
        coords=coords,
    )


def test_extract_and_derive_edmonton_point(tmp_path: Path) -> None:
    cfg = EdmontonConfig(output_dir=tmp_path)
    ds_det = derive_wind_and_snow(extract_edmonton_point(_make_synthetic_dataset(False), cfg.lat, cfg.lon))
    ds_ens = derive_wind_and_snow(extract_edmonton_point(_make_synthetic_dataset(True), cfg.lat, cfg.lon))

    assert "ws10m_kmh" in ds_det
    assert "snow_cum_cm" in ds_det
    assert float(ds_det["snow_cum_cm"].isel(lead_time=-1)) >= 0.0

    summary = compute_ensemble_summary(ds_ens)
    assert "peak_wind_mean_kmh" in summary
    assert 0.0 <= summary["prob_wind_gt_40kmh"] <= 1.0

    report = generate_report({"persistence": ds_det, "sfno_ensemble": ds_ens}, cfg)
    assert report.exists()
    assert (tmp_path / "edmonton_final_report.pdf").exists()
    assert (tmp_path / "edmonton_wind_meteogram.png").exists()
    assert (tmp_path / "edmonton_wind_rose.png").exists()
    assert (tmp_path / "edmonton_temp_plume.png").exists()
    assert (tmp_path / "edmonton_snow_accumulation.png").exists()
