"""End-to-end Earth2Studio pipeline for Edmonton 72h wind & snow analysis."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from earth2studio.data import GFS
from earth2studio.io import XarrayBackend
from earth2studio.models.px import (
    AIFS,
    Aurora,
    FCN3,
    GraphCastOperational,
    Persistence,
    SFNO,
)
from earth2studio.perturbation import HemisphericCentredBredVector, SphericalGaussian
from earth2studio.run import deterministic, ensemble

from edmonton_analysis.config import EdmontonConfig
from edmonton_analysis.stats_and_report import generate_report


def latest_gfs_cycle(now: datetime | None = None) -> datetime:
    """Return the most recent 00Z or 12Z GFS cycle at least 4 hours old."""
    now = now or datetime.now(timezone.utc)
    candidate = now - timedelta(hours=4)
    hour = 12 if candidate.hour >= 12 else 0
    return candidate.replace(hour=hour, minute=0, second=0, microsecond=0, tzinfo=None)


def load_prognostic_model(name: str, device: torch.device):
    """Load an Earth2Studio prognostic model by short name."""
    registry = {
        "sfno": lambda: SFNO.load_model(SFNO.load_default_package()),
        "fcn3": lambda: FCN3.load_model(FCN3.load_default_package()),
        "aurora": lambda: Aurora.load_model(Aurora.load_default_package()),
        "aifs": lambda: AIFS.load_model(AIFS.load_default_package()),
        "graphcast": lambda: GraphCastOperational.load_model(
            GraphCastOperational.load_default_package()
        ),
        "persistence": lambda: Persistence(
            variables=["u10m", "v10m", "t2m", "u100m", "v100m"]
        ),
    }
    if name not in registry:
        raise ValueError(f"Unknown prognostic model: {name}")
    return registry[name]().to(device)


def extract_edmonton_point(ds: xr.Dataset, lat: float, lon: float) -> xr.Dataset:
    """Bilinearly interpolate a global/regional Dataset to Edmonton coordinates."""
    return ds.interp(lat=lat, lon=lon, method="linear")


def derive_wind_and_snow(ds: xr.Dataset) -> xr.Dataset:
    """Compute wind speed, direction, and temperature-partitioned snowfall."""
    out = ds.copy()
    if "u10m" in out and "v10m" in out:
        ws10 = np.hypot(out["u10m"], out["v10m"])
        out["ws10m"] = ws10
        out["ws10m_kmh"] = ws10 * 3.6
        out["wdir10m"] = (270.0 - np.degrees(np.arctan2(out["v10m"], out["u10m"]))) % 360.0

    if "u100m" in out and "v100m" in out:
        ws100 = np.hypot(out["u100m"], out["v100m"])
        out["ws100m"] = ws100
        out["ws100m_kmh"] = ws100 * 3.6

    if "t2m" in out:
        out["t2m_c"] = out["t2m"] - 273.15

    if "tp" in out and "t2m" in out:
        # Partition total precipitation (m -> mm) into snow when t2m <= 273.15 K
        tp_mm = out["tp"] * 1000.0
        is_snow = out["t2m"] <= 273.15
        # Simple temperature-dependent snow-to-liquid ratio (10:1 near 0C, 15:1 below -10C)
        slr = xr.where(out["t2m"] <= 263.15, 15.0, 10.0)
        out["snow_6h_cm"] = xr.where(is_snow, (tp_mm * slr) / 10.0, 0.0)
        if "lead_time" in out["snow_6h_cm"].dims:
            out["snow_cum_cm"] = out["snow_6h_cm"].cumsum(dim="lead_time")

    return out


def run_pipeline(config: EdmontonConfig, init_time: datetime | None = None) -> dict[str, xr.Dataset]:
    """Execute multi-model deterministic, ensemble, and diagnostic workflows."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    init_time = init_time or latest_gfs_cycle()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    data_source = GFS()
    results: dict[str, xr.Dataset] = {}

    # 1. Multi-model deterministic forecasts
    for model_name in config.deterministic_models:
        model = load_prognostic_model(model_name, device)
        io = XarrayBackend()
        deterministic([init_time], config.nsteps, model, data_source, io)
        pt_ds = extract_edmonton_point(io.root, config.lat, config.lon)
        results[model_name] = derive_wind_and_snow(pt_ds)

    # 2. Ensemble forecast with SFNO + SphericalGaussian / HCBV perturbation
    ens_model = load_prognostic_model("sfno", device)
    perturbation = (
        HemisphericCentredBredVector(ens_model, data_source, noise_amplitude=0.05)
        if config.mode == "full"
        else SphericalGaussian(noise_amplitude=0.05)
    )
    ens_io = XarrayBackend()
    ensemble(
        [init_time],
        config.nsteps,
        config.ensemble_members,
        ens_model,
        data_source,
        ens_io,
        perturbation,
    )
    results["sfno_ensemble"] = derive_wind_and_snow(
        extract_edmonton_point(ens_io.root, config.lat, config.lon)
    )

    # 3. Save combined outputs to NetCDF4 & Zarr
    combined = xr.concat(
        [ds.expand_dims(model=[name]) for name, ds in results.items() if "ensemble" not in ds.dims],
        dim="model",
    )
    combined.to_netcdf(config.netcdf_path)
    results["sfno_ensemble"].to_zarr(config.zarr_path, mode="w")

    # 4. Generate statistics & visual report
    generate_report(results, config)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Edmonton 72h Wind & Snow Analysis (Earth2Studio)")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast")
    parser.add_argument("--nsteps", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/edmonton"))
    args = parser.parse_args()

    cfg = EdmontonConfig(mode=args.mode, nsteps=args.nsteps, output_dir=args.output_dir)
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
