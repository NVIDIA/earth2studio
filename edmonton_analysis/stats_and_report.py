"""Statistics and visual reporting for Edmonton 72h wind & snow analysis."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from edmonton_analysis.config import EdmontonConfig


def compute_ensemble_summary(ens_ds: xr.Dataset) -> dict[str, float]:
    """Compute peak wind, wind exceedance probability (>40 km/h), and spread."""
    summary: dict[str, float] = {}
    if "ws10m_kmh" in ens_ds:
        ws = ens_ds["ws10m_kmh"]
        summary["peak_wind_mean_kmh"] = float(ws.mean(dim="ensemble").max())
        summary["peak_wind_max_kmh"] = float(ws.max())
        summary["prob_wind_gt_40kmh"] = float((ws > 40.0).any(dim="lead_time").mean(dim="ensemble"))
        summary["mean_wind_spread_kmh"] = float(ws.std(dim="ensemble").mean())
    if "t2m_c" in ens_ds:
        summary["min_temp_c"] = float(ens_ds["t2m_c"].mean(dim="ensemble").min())
        summary["max_temp_c"] = float(ens_ds["t2m_c"].mean(dim="ensemble").max())
    if "snow_cum_cm" in ens_ds:
        summary["total_snow_mean_cm"] = float(ens_ds["snow_cum_cm"].isel(lead_time=-1).mean(dim="ensemble"))
    return summary


def plot_wind_meteogram(results: dict[str, xr.Dataset], out_path: Path) -> Path:
    """Plot 72h Edmonton 10m wind speed across deterministic models and ensemble."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, ds in results.items():
        if "ws10m_kmh" not in ds:
            continue
        hours = np.arange(ds.sizes["lead_time"]) * 6
        if "ensemble" in ds.dims:
            vals = ds["ws10m_kmh"].squeeze(drop=True)
            mean = vals.mean(dim="ensemble")
            std = vals.std(dim="ensemble")
            ax.plot(hours, mean, label=f"{name} (mean)", linewidth=2.5, color="tab:blue")
            ax.fill_between(hours, mean - std, mean + std, alpha=0.2, color="tab:blue", label=f"{name} (±1σ)")
        else:
            ax.plot(hours, ds["ws10m_kmh"].squeeze(drop=True), label=name, linestyle="--")

    ax.axhline(40.0, color="tab:red", linestyle=":", label="40 km/h threshold")
    ax.set_title("Edmonton (53.55°N, 113.49°W) — 72h 10m Wind Speed")
    ax.set_xlabel("Lead Time (hours)")
    ax.set_ylabel("Wind Speed (km/h)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_temp_snow_plume(results: dict[str, xr.Dataset], out_path: Path) -> Path:
    """Plot 72h Edmonton 2m temperature and cumulative snowfall (if available)."""
    fig, ax1 = plt.subplots(figsize=(10, 5))
    for name, ds in results.items():
        if "t2m_c" not in ds:
            continue
        hours = np.arange(ds.sizes["lead_time"]) * 6
        if "ensemble" in ds.dims:
            vals = ds["t2m_c"].squeeze(drop=True)
            mean = vals.mean(dim="ensemble")
            std = vals.std(dim="ensemble")
            ax1.plot(hours, mean, label=f"{name} T2m (mean)", linewidth=2.5, color="tab:orange")
            ax1.fill_between(hours, mean - std, mean + std, alpha=0.2, color="tab:orange")
        else:
            ax1.plot(hours, ds["t2m_c"].squeeze(drop=True), label=f"{name} T2m", linestyle="--")

    ax1.axhline(0.0, color="tab:cyan", linestyle=":", label="0°C freezing")
    ax1.set_title("Edmonton (53.55°N, 113.49°W) — 72h 2m Temperature")
    ax1.set_xlabel("Lead Time (hours)")
    ax1.set_ylabel("2m Temperature (°C)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_wind_rose(results: dict[str, xr.Dataset], out_path: Path) -> Path:
    """Plot polar wind rose of 10m wind direction and speed."""
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "polar"})
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    for name, ds in results.items():
        if "wdir10m" not in ds or "ws10m_kmh" not in ds:
            continue
        wdir = np.deg2rad(ds["wdir10m"].values.ravel())
        ws = ds["ws10m_kmh"].values.ravel()
        ax.scatter(wdir, ws, alpha=0.65, label=name, s=35)
    ax.set_title("Edmonton 72h 10m Wind Rose (km/h)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_snow_accumulation(results: dict[str, xr.Dataset], out_path: Path) -> Path:
    """Plot 6-hour and cumulative snowfall (cm)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, ds in results.items():
        if "snow_cum_cm" not in ds:
            continue
        hours = np.arange(ds.sizes["lead_time"]) * 6
        if "ensemble" in ds.dims:
            vals = ds["snow_cum_cm"].squeeze(drop=True)
            mean = vals.mean(dim="ensemble")
            std = vals.std(dim="ensemble")
            ax.plot(hours, mean, label=f"{name} (mean)", linewidth=2.5, color="tab:purple")
            ax.fill_between(hours, np.maximum(0, mean - std), mean + std, alpha=0.2, color="tab:purple")
        else:
            ax.plot(hours, ds["snow_cum_cm"].squeeze(drop=True), label=name, linestyle="--")
    ax.set_title("Edmonton (53.55°N, 113.49°W) — 72h Cumulative Snowfall (cm)")
    ax.set_xlabel("Lead Time (hours)")
    ax.set_ylabel("Cumulative Snow (cm)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_pdf_report(
    results: dict[str, xr.Dataset],
    config: EdmontonConfig,
    ens_summary: dict[str, float],
    image_paths: list[Path],
) -> Path:
    """Compile a multi-page visual PDF report with summary metrics and all plots."""
    pdf_path = config.output_dir / "edmonton_final_report.pdf"
    with PdfPages(pdf_path) as pdf:
        # Page 1: Executive Summary
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.axis("off")
        lines = [
            "Edmonton 72-Hour Wind & Snow Analysis",
            f"Coordinates: {config.lat}°N, {config.lon}°E  |  Mode: {config.mode}",
            f"Horizon: {config.nsteps * config.step_hours} hours ({config.nsteps} × {config.step_hours}h)",
            "",
            "Ensemble Summary:",
        ] + [f"  • {k}: {v:.2f}" for k, v in ens_summary.items()]
        ax.text(0.05, 0.92, "\n".join(lines), va="top", fontsize=13, family="monospace")
        pdf.savefig(fig)
        plt.close(fig)

        # Subsequent pages: embed each generated PNG
        for img_path in image_paths:
            if not img_path.exists():
                continue
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.imshow(plt.imread(img_path))
            ax.axis("off")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    return pdf_path


def generate_report(results: dict[str, xr.Dataset], config: EdmontonConfig) -> Path:
    """Generate plots, a multi-page PDF report, and a markdown summary."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    wind_png = plot_wind_meteogram(results, config.output_dir / "edmonton_wind_meteogram.png")
    rose_png = plot_wind_rose(results, config.output_dir / "edmonton_wind_rose.png")
    temp_png = plot_temp_snow_plume(results, config.output_dir / "edmonton_temp_plume.png")
    snow_png = plot_snow_accumulation(results, config.output_dir / "edmonton_snow_accumulation.png")

    ens_summary = (
        compute_ensemble_summary(results["sfno_ensemble"])
        if "sfno_ensemble" in results
        else {}
    )

    pdf_path = generate_pdf_report(
        results, config, ens_summary, [wind_png, rose_png, temp_png, snow_png]
    )

    lines = [
        "# Edmonton 72-Hour Wind & Snow Analysis",
        f"- **Coordinates**: {config.lat}°N, {config.lon}°E",
        f"- **Mode**: `{config.mode}` ({config.nsteps} steps × {config.step_hours}h)",
        f"- **PDF Report**: `{pdf_path.name}`",
        "",
        "## Ensemble Summary (`sfno_ensemble`)",
    ]
    for k, v in ens_summary.items():
        lines.append(f"- **{k}**: {v:.2f}")
    lines.extend([
        "",
        "## Plots",
        f"- Wind Meteogram: `{wind_png.name}`",
        f"- Wind Rose: `{rose_png.name}`",
        f"- Temperature Plume: `{temp_png.name}`",
        f"- Snow Accumulation: `{snow_png.name}`",
    ])

    report_path = config.output_dir / "edmonton_summary.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
