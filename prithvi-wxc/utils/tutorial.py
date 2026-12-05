"""Helpers for the Prithvi WxC tutorial notebooks.

The notebooks keep the model-specific steps (datasets, scalers, model
construction, inference) visible. This module holds the repetitive parts:
locating folders, describing variables, building the model from its config,
area-weighted scores, and map plotting.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Paths and device
# ---------------------------------------------------------------------------


def find_wxc_root(start: Path | None = None) -> Path:
    """Return the ``prithvi-wxc`` folder, searching upwards from ``start``.

    Works whether Jupyter was started from the repository root, from
    ``prithvi-wxc/`` or from ``prithvi-wxc/notebooks/``.
    """
    start = (start or Path.cwd()).resolve()
    for directory in (start, *start.parents):
        for candidate in (directory, directory / "prithvi-wxc"):
            if (candidate / "PrithviWxC" / "model.py").is_file():
                return candidate
    raise FileNotFoundError(
        "Could not find the prithvi-wxc folder. Start Jupyter from the "
        "repository root or one of its subdirectories."
    )


def add_to_path(root: Path) -> None:
    """Make ``PrithviWxC`` and ``utils`` importable from ``root``."""
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def default_device() -> torch.device:
    """CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_summary(device: torch.device) -> str:
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        return f"cuda — {props.name}, {props.total_memory / 1024**3:.0f} GB"
    if device.type == "mps":
        return "mps — Apple silicon GPU (memory shared with the CPU)"
    return "cpu — expect a forward pass to take several minutes"


# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------

#: Long names and units of the MERRA-2 variables used by Prithvi WxC.
VARIABLE_INFO: dict[str, tuple[str, str]] = {
    # Surface (single-level) variables
    "EFLUX": ("Total latent energy flux", "W m⁻²"),
    "GWETROOT": ("Root-zone soil wetness", "1"),
    "HFLUX": ("Sensible heat flux", "W m⁻²"),
    "LAI": ("Leaf area index", "m² m⁻²"),
    "LWGAB": ("Surface absorbed longwave radiation", "W m⁻²"),
    "LWGEM": ("Longwave flux emitted from surface", "W m⁻²"),
    "LWTUP": ("Upwelling longwave flux at top of atmosphere", "W m⁻²"),
    "PS": ("Surface pressure", "Pa"),
    "QV2M": ("2-m specific humidity", "kg kg⁻¹"),
    "SLP": ("Sea-level pressure", "Pa"),
    "SWGNT": ("Surface net downward shortwave flux", "W m⁻²"),
    "SWTNT": ("Top-of-atmosphere net downward shortwave flux", "W m⁻²"),
    "T2M": ("2-m air temperature", "K"),
    "TQI": ("Total precipitable ice water", "kg m⁻²"),
    "TQL": ("Total precipitable liquid water", "kg m⁻²"),
    "TQV": ("Total precipitable water vapour", "kg m⁻²"),
    "TS": ("Surface skin temperature", "K"),
    "U10M": ("10-m eastward wind", "m s⁻¹"),
    "V10M": ("10-m northward wind", "m s⁻¹"),
    "Z0M": ("Surface roughness", "m"),
    # Static surface variables
    "FRACI": ("Ice-covered fraction of grid cell", "1"),
    "FRLAND": ("Land fraction of grid cell", "1"),
    "FROCEAN": ("Ocean fraction of grid cell", "1"),
    "PHIS": ("Surface geopotential", "m² s⁻²"),
    # Vertical (multi-level) variables
    "CLOUD": ("Cloud fraction", "1"),
    "H": ("Mid-layer height", "m"),
    "OMEGA": ("Vertical pressure velocity", "Pa s⁻¹"),
    "PL": ("Mid-level pressure", "Pa"),
    "QI": ("Cloud ice mixing ratio", "kg kg⁻¹"),
    "QL": ("Cloud liquid water mixing ratio", "kg kg⁻¹"),
    "QV": ("Specific humidity", "kg kg⁻¹"),
    "T": ("Air temperature", "K"),
    "U": ("Eastward wind", "m s⁻¹"),
    "V": ("Northward wind", "m s⁻¹"),
}


def build_variable_names(surface_vars, vertical_vars, levels) -> list[str]:
    """Channel names in the order the model uses: surface, then var × level."""
    return list(surface_vars) + [
        f"{var}_level_{level}" for var in vertical_vars for level in levels
    ]


def describe_variable(name: str) -> str:
    """'T_level_72.0' -> 'Air temperature, model level 72 [K]'."""
    base, _, level = name.partition("_level_")
    long_name, units = VARIABLE_INFO.get(base, (base, "?"))
    where = f", model level {float(level):g}" if level else ""
    return f"{long_name}{where} [{units}]"


def variable_table(surface_vars, static_surface_vars, vertical_vars) -> pd.DataFrame:
    rows = []
    for kind, names in (
        ("surface (predicted)", surface_vars),
        ("static (input only)", static_surface_vars),
        ("vertical, per level (predicted)", vertical_vars),
    ):
        for name in names:
            long_name, units = VARIABLE_INFO.get(name, (name, "?"))
            rows.append({"variable": name, "type": kind,
                         "description": long_name, "units": units})
    return pd.DataFrame(rows).set_index("variable")


def channel(tensor: torch.Tensor, variable_names: list[str], name: str) -> np.ndarray:
    """Pick one variable from a ``[batch, parameter, lat, lon]`` tensor."""
    return tensor[0, variable_names.index(name)].float().cpu().numpy()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def build_model(config: dict, scalers: dict, *, residual: str, masking_mode: str,
                masking_ratio: float, encoder_shifting: bool,
                decoder_shifting: bool, positional_encoding: str):
    """Construct ``PrithviWxC`` from the ``params`` block of a Hugging Face config.

    ``scalers`` holds the tensors returned by ``input_scalers``,
    ``static_input_scalers`` and ``output_scalers``.
    """
    from PrithviWxC.model import PrithviWxC

    p = config["params"]
    return PrithviWxC(
        in_channels=p["in_channels"],
        input_size_time=p["input_size_time"],
        in_channels_static=p["in_channels_static"],
        input_scalers_mu=scalers["in_mu"],
        input_scalers_sigma=scalers["in_sig"],
        input_scalers_epsilon=p["input_scalers_epsilon"],
        static_input_scalers_mu=scalers["static_mu"],
        static_input_scalers_sigma=scalers["static_sig"],
        static_input_scalers_epsilon=p["static_input_scalers_epsilon"],
        # output_scalers() returns variances; the model wants standard deviations
        output_scalers=scalers["output_sig"] ** 0.5,
        n_lats_px=p["n_lats_px"],
        n_lons_px=p["n_lons_px"],
        patch_size_px=p["patch_size_px"],
        mask_unit_size_px=p["mask_unit_size_px"],
        mask_ratio_inputs=masking_ratio,
        mask_ratio_targets=0.0,
        embed_dim=p["embed_dim"],
        n_blocks_encoder=p["n_blocks_encoder"],
        n_blocks_decoder=p["n_blocks_decoder"],
        mlp_multiplier=p["mlp_multiplier"],
        n_heads=p["n_heads"],
        dropout=p["dropout"],
        drop_path=p["drop_path"],
        parameter_dropout=p["parameter_dropout"],
        residual=residual,
        masking_mode=masking_mode,
        encoder_shifting=encoder_shifting,
        decoder_shifting=decoder_shifting,
        positional_encoding=positional_encoding,
        checkpoint_encoder=[],
        checkpoint_decoder=[],
    )


def count_parameters(model: torch.nn.Module) -> pd.Series:
    """Parameter counts of the model's top-level components."""
    counts = {
        name: sum(p.numel() for p in module.parameters())
        for name, module in model.named_children()
    }
    counts = {k: v for k, v in counts.items() if v}
    counts["total"] = sum(p.numel() for p in model.parameters())
    return pd.Series(counts, name="parameters")


def batch_to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def describe_batch(batch: dict) -> pd.DataFrame:
    rows = [{"key": k, "shape": tuple(v.shape), "dtype": str(v.dtype).replace("torch.", "")}
            for k, v in batch.items() if isinstance(v, torch.Tensor)]
    return pd.DataFrame(rows).set_index("key")


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def latitude_weights(lat: np.ndarray) -> np.ndarray:
    """cos(latitude) weights, normalised to mean 1.

    Grid cells shrink towards the poles, so an unweighted mean over a
    latitude–longitude grid over-counts polar regions.
    """
    w = np.cos(np.deg2rad(lat))
    return w / w.mean()


def weighted_rmse(prediction: np.ndarray, truth: np.ndarray, lat: np.ndarray) -> float:
    w = latitude_weights(lat)[:, None]
    return float(np.sqrt(np.mean(w * (prediction - truth) ** 2)))


def weighted_bias(prediction: np.ndarray, truth: np.ndarray, lat: np.ndarray) -> float:
    w = latitude_weights(lat)[:, None]
    return float(np.mean(w * (prediction - truth)))


def weighted_acc(prediction: np.ndarray, truth: np.ndarray, climate: np.ndarray,
                 lat: np.ndarray) -> float:
    """Anomaly correlation coefficient: correlation of departures from climatology."""
    w = latitude_weights(lat)[:, None]
    pa, ta = prediction - climate, truth - climate
    return float(np.sum(w * pa * ta) / np.sqrt(np.sum(w * pa**2) * np.sum(w * ta**2)))


def score_table(forecasts: dict[str, torch.Tensor], truth: torch.Tensor,
                variables: list[str], variable_names: list[str], lat: np.ndarray,
                metric: str = "rmse", climate: torch.Tensor | None = None) -> pd.DataFrame:
    """Latitude-weighted score of each forecast for each variable."""
    rows = {}
    y = {v: channel(truth, variable_names, v) for v in variables}
    clim = {v: channel(climate, variable_names, v) for v in variables} if climate is not None else None
    for label, forecast in forecasts.items():
        row = {}
        for v in variables:
            f = channel(forecast, variable_names, v)
            if metric == "rmse":
                row[v] = weighted_rmse(f, y[v], lat)
            elif metric == "bias":
                row[v] = weighted_bias(f, y[v], lat)
            elif metric == "acc":
                row[v] = weighted_acc(f, y[v], clim[v], lat)
            else:
                raise ValueError(metric)
        rows[label] = row
    table = pd.DataFrame(rows).T
    if metric != "acc":
        table.columns = [f"{v} [{VARIABLE_INFO.get(v.partition('_level_')[0], ('', '?'))[1]}]"
                         for v in table.columns]
    return table


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _extent(lat: np.ndarray, lon: np.ndarray) -> list[float]:
    dlat = lat[1] - lat[0]
    dlon = lon[1] - lon[0]
    return [lon[0] - dlon / 2, lon[-1] + dlon / 2, lat[0] - dlat / 2, lat[-1] + dlat / 2]


def _limits(values: np.ndarray, diverging: bool) -> tuple[float, float]:
    if diverging:
        vmax = float(np.nanpercentile(np.abs(values), 99)) or 1.0
        return -vmax, vmax
    vmin, vmax = np.nanpercentile(values, [1, 99])
    return float(vmin), float(vmax)


def plot_maps(fields: dict[str, np.ndarray], lat: np.ndarray, lon: np.ndarray, *,
              title: str | None = None, units: str = "", cmap: str = "viridis",
              shared_scale: bool = True, diverging: bool = False,
              ncols: int | None = None, land_mask: np.ndarray | None = None,
              region: tuple[float, float, float, float] | None = None):
    """Plot one or more maps side by side.

    ``shared_scale`` puts every panel on one colour scale so that they can be
    compared directly. ``diverging`` centres the scale on zero (use it for
    errors and anomalies, with a diverging ``cmap`` such as ``"RdBu_r"``).
    ``land_mask`` (for example FRLAND) draws coastlines as a 0.5 contour.
    ``region`` = ``(lon_min, lon_max, lat_min, lat_max)`` zooms in; colour
    limits are then computed from the region only.
    """
    if region is not None:
        rows = (lat >= region[2]) & (lat <= region[3])
        cols = (lon >= region[0]) & (lon <= region[1])
        fields = {k: v[rows][:, cols] for k, v in fields.items()}
        land_mask = land_mask[rows][:, cols] if land_mask is not None else None
        lat, lon = lat[rows], lon[cols]
    n = len(fields)
    ncols = ncols or min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 2.9 * nrows + 0.5),
                             squeeze=False, constrained_layout=True)
    if shared_scale:
        shared = _limits(np.concatenate([f.ravel() for f in fields.values()]), diverging)
    extent = _extent(lat, lon)
    for ax, (label, field) in zip(axes.flat, fields.items()):
        vmin, vmax = shared if shared_scale else _limits(field.ravel(), diverging)
        image = ax.imshow(field, origin="lower", extent=extent, cmap=cmap, vmin=vmin,
                          vmax=vmax, aspect="auto", interpolation="nearest")
        if land_mask is not None:
            ax.contour(lon, lat, land_mask, levels=[0.5], colors="k", linewidths=0.4)
        ax.set_title(label, fontsize=10)
        if region is None:
            ax.set_xticks(range(-180, 181, 60))
            ax.set_yticks(range(-90, 91, 30))
        ax.tick_params(labelsize=8)
        if not shared_scale:
            fig.colorbar(image, ax=ax, shrink=0.85, label=units)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    if shared_scale:
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.85, label=units)
    if title:
        fig.suptitle(title)
    return fig


def mask_to_pixels(mask_global: torch.Tensor, mask_unit_size_px) -> np.ndarray:
    """Expand a ``[n_lat_units, n_lon_units]`` mask to the pixel grid."""
    m = mask_global.cpu().numpy().astype(float)
    return np.kron(m, np.ones(tuple(mask_unit_size_px)))


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------

CORE_REPO = "ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M"
ROLLOUT_REPO = "ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M-rollout"
SCALER_FILES = [
    "climatology/musigma_surface.nc",
    "climatology/musigma_vertical.nc",
    "climatology/anomaly_variance_surface.nc",
    "climatology/anomaly_variance_vertical.nc",
]
#: MERRA-2 sample files on Hugging Face cover every day of 2020.
SAMPLE_YEAR = 2020


def sample_times(issue_time, input_time: int, lead_time: int, step: int | None = None):
    """Timestamps a sample needs.

    Returns ``(inputs, targets)``. ``inputs`` are the two input times
    (``issue_time + input_time`` and ``issue_time``). ``targets`` holds the
    target time, or every intermediate target when ``step`` (hours per
    rollout step) is given.
    """
    issue_time = pd.Timestamp(issue_time)
    inputs = [issue_time + pd.Timedelta(hours=input_time), issue_time]
    if step is None:
        targets = [issue_time + pd.Timedelta(hours=lead_time)]
    else:
        targets = list(pd.date_range(issue_time + pd.Timedelta(hours=step),
                                     issue_time + pd.Timedelta(hours=lead_time),
                                     freq=f"{step}h"))
    for t in (*inputs, *targets):
        if t.hour % 3 or t.minute or t.year != SAMPLE_YEAR:
            raise ValueError(
                f"{t} is not available: the sample data is 3-hourly "
                f"(00, 03, …, 21 UTC) and covers {SAMPLE_YEAR} only."
            )
    return inputs, targets


def download_sample_data(data_dir: Path, inputs, targets) -> dict[str, Path]:
    """Download the MERRA-2 days, climatology and scalers a sample needs.

    Only the climatology for the target time(s) is fetched: with
    ``residual="climate"`` the model predicts a departure from the
    climatology at the time it is forecasting.
    """
    from huggingface_hub import snapshot_download

    days = sorted({t.strftime("%Y%m%d") for t in (*inputs, *targets)})
    patterns = [f"merra-2/MERRA2_sfc_{d}.nc" for d in days]
    patterns += [f"merra-2/MERRA_pres_{d}.nc" for d in days]
    for t in targets:
        doy, hour = min(t.dayofyear, 365), t.hour
        patterns += [f"climatology/climate_{kind}_doy{doy:03d}_hour{hour:02d}.nc"
                     for kind in ("surface", "vertical")]
    patterns += SCALER_FILES
    snapshot_download(repo_id=CORE_REPO, allow_patterns=patterns, local_dir=data_dir)
    return {"merra2": data_dir / "merra-2", "climatology": data_dir / "climatology"}


def download_config(data_dir: Path, repo_id: str) -> Path:
    from huggingface_hub import hf_hub_download

    name = "rollout" if repo_id == ROLLOUT_REPO else "core"
    return Path(hf_hub_download(repo_id=repo_id, filename="config.yaml",
                                local_dir=data_dir / "configs" / name))


def download_weights(data_dir: Path, repo_id: str) -> Path:
    """Download (about 28 GB, once) and return the path of a checkpoint."""
    from huggingface_hub import hf_hub_download

    filename = ("prithvi.wxc.rollout.2300m.v1.pt" if repo_id == ROLLOUT_REPO
                else "prithvi.wxc.2300m.v1.pt")
    return Path(hf_hub_download(repo_id=repo_id, filename=filename,
                                local_dir=data_dir / "weights"))


# ---------------------------------------------------------------------------
# Masking
# ---------------------------------------------------------------------------


class encoder_shifting_disabled:
    """Context manager that turns off Swin-style window shifting in the encoder.

    Encoder shifting needs the full grid of mask units, so it cannot be used
    when some units are masked (they are removed before the encoder). During
    pretraining with masking it was off; this restores that setting
    temporarily, for masked inference with a model built with
    ``encoder_shifting=True``.
    """

    def __init__(self, model):
        self.block = model.encoder.lgl_block

    def __enter__(self):
        from PrithviWxC.model import _Shift

        self.original = self.block.shifter
        self.block.shifter = _Shift()
        return self

    def __exit__(self, *exc):
        self.block.shifter = self.original
        return False
