"""Configuration for Edmonton 72-hour wind and snow analysis."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EdmontonConfig:
    """Configuration for the Edmonton 72h Earth2Studio analysis pipeline."""

    lat: float = 53.55
    lon: float = 246.51  # 113.49 W in 0-360E convention
    nsteps: int = 12  # 72h at 6h intervals
    step_hours: int = 6
    mode: str = "fast"  # "fast" or "full"
    output_dir: Path = field(default_factory=lambda: Path("outputs/edmonton"))

    @property
    def deterministic_models(self) -> list[str]:
        """Return prognostic model names for the selected mode."""
        if self.mode == "full":
            return ["sfno", "fcn3", "aurora", "aifs", "graphcast", "persistence"]
        return ["sfno", "persistence"]

    @property
    def ensemble_members(self) -> int:
        """Return number of ensemble members for the selected mode."""
        return 10 if self.mode == "full" else 4

    @property
    def zarr_path(self) -> Path:
        return self.output_dir / "edmonton_forecast.zarr"

    @property
    def netcdf_path(self) -> Path:
        return self.output_dir / "edmonton_forecast.nc"
