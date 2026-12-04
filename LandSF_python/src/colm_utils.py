import os
import datetime
import socket
import struct
import f90nml
import logging
from functools import partial
from typing import Optional, Tuple, List

import xarray as xr
import torch
from torch.utils.data import Dataset
import numpy as np
import matplotlib.pyplot as plt

import cartopy.crs as ccrs
import cartopy.feature as cfeature

from matplotlib.colors import Normalize
import matplotlib.animation as animation

# ============================================================================
# CoLMh2o_Dataset: Diffusion model training dataset for China Grid f_wliq_soisno variable
# ============================================================================

class Dataset_CoLMh2o(Dataset):
    """
    Diffusion model training dataset for China Grid f_wliq_soisno variable.

    Wraps an in-memory data array (anomaly, shape [N, C, H, W]) and provides
    z-score normalization using the sample mean/std per grid point.

    Attributes:
        x0_denormalized (torch.Tensor): Raw (anomaly) data [N, C, H, W]
        x0_normalized (torch.Tensor):   Z-score normalized data [N, C, H, W] (cached)
        mean_x, std_x (torch.Tensor):   Normalization statistics [C, H, W]
        mask_nan (torch.Tensor):        Boolean land mask [H, W]
    """
    def __init__(self, opt=None, x0: Optional[torch.Tensor] = None, mask_nan=None,
                 use_sample_mean_std: bool = False):
        """
        Args:
            opt (dict, optional): Configuration dictionary (kept for compatibility).
            x0 (torch.Tensor): Data array, shape [N, C, H, W].
            mask_nan (np.ndarray or torch.Tensor, optional): Boolean land mask [H, W].
            use_sample_mean_std (bool): If True, z-score normalize x0 using its
                                        sample mean/std; otherwise mean=0, std=1.
        """
        super().__init__()
        self.opt = opt if opt is not None else {}
        self.use_sample_mean_std = use_sample_mean_std
        if x0 is None:
            raise ValueError("x0 must be provided.")
        self.x0_denormalized = x0
        self.total_samples = x0.size(0)

        self._load_mask_nan(mask_nan)

        if self.use_sample_mean_std:
            self._load_sample_mean_std_from_x0()
        else:
            self.mean_x = torch.zeros(1, 1, 1)  # no normalization: mean=0, std=1
            self.std_x = torch.ones(1, 1, 1)

        self._cache_x0_normalized()

    def _cache_x0_normalized(self):
        """Compute and cache x0_normalized once mean_x and std_x are available."""
        self.x0_normalized = (self.x0_denormalized - self.mean_x) / self.std_x

    def _load_mask_nan(self, mask_nan):
        """Convert mask_nan to a boolean tensor of shape [H, W]."""
        if mask_nan is None:
            raise ValueError("mask_nan must be provided.")
        if mask_nan.dtype != torch.bool:
            mask_nan = torch.tensor(mask_nan, dtype=torch.bool)
        if mask_nan.ndim > 2:
            raise ValueError(f"mask_nan should have shape [lat, lon], but got {mask_nan.shape}")
        self.mask_nan = mask_nan

    def _load_sample_mean_std_from_x0(self):
        """
        Calculate mean and std from x0 samples for z-score normalization
        (across the sample dimension, per grid point).
        """
        mean_sample = torch.mean(self.x0_denormalized, dim=0)  # [C, H, W]
        std_sample = torch.std(self.x0_denormalized, dim=0)    # [C, H, W]

        # Handle NaN in mean/std (from all-NaN columns): mean -> 0, std -> small floor
        for c in range(mean_sample.shape[0]):
            mean_sample[c][torch.isnan(mean_sample[c])] = 0.0
            std_sample[c][torch.isnan(std_sample[c])] = 1e-8
            std_sample[c] = torch.maximum(std_sample[c], torch.tensor(1e-8))

        self.mean_x = mean_sample
        self.std_x = std_sample

    def __len__(self):
        """Return the total number of samples."""
        return self.total_samples

    def __getitem__(self, index):
        """Return the z-score normalized sample at index as {'x0': ...}."""
        return {'x0': self.x0_normalized[index]}


# ============================================================================
# function to save samples to NetCDF
# ============================================================================

def save_samples_to_netcdf(
    x_samples: np.ndarray,
    save_path: str,
    var_name: str = "f_wliq_soisno",
    is_convert_to_mass: bool = False,
    lat_coords: Optional[np.ndarray] = None,
    lon_coords: Optional[np.ndarray] = None,
    soilsnow_names: Optional[list] = None,
    time_dim_name: str = "sample",
    compress: bool = True,
    mean_x_samples: Optional[np.ndarray] = None,
    std_x_samples: Optional[np.ndarray] = None,
) -> None:
    """
    Save pre-processed (denormalized) soil moisture samples to NetCDF file.
    When `is_convert_to_mass` is True, convert from volume water content (m³/m³) to mass water content (kg/m²) before saving.
    The layer depths [0.0175, 0.0451] are bottom boundaries, so layer thicknesses are:
    - Layer 0 (0 -> 0.0175 m): thickness = 0.0175 m, mass conversion: x * 0.0175 * 1000 = x * 17.5
    - Layer 1 (0.0175 -> 0.0451 m): thickness = 0.0276 m, mass conversion: x * 0.0276 * 1000 = x * 27.6

    Args:
        x_samples: Pre-processed sampled data array (NumPy) with shape [batch, soilsnow, lat, lon].
                   Must be denormalized to original physical scale (0~0.5 m³/m³) in advance.
        save_path: Full path to save NetCDF file (e.g., "./sampled_h2o.nc").
                   Parent directory will be created automatically if not exists.
        var_name: Name of the variable to store soil moisture data in NetCDF (default: "f_wliq_soisno").
        is_convert_to_mass: Whether to convert from volume water content (m³/m³) to mass water content (kg/m²) using layer-specific coefficients (default: False).
        lat_coords: Optional latitude coordinates array with shape [lat] (degrees_north),
                    default: 0 to lat-1 if None.
        lon_coords: Optional longitude coordinates array with shape [lon] (degrees_east),
                    default: 0 to lon-1 if None.
        soilsnow_names: Optional list of soil/snow layer names (e.g., ["top_soil", "deep_soil"]),
                        default: ["soilsnow_0", "soilsnow_1", ...] if None.
        time_dim_name: Name of batch dimension (default: "sample").
        compress: Enable zlib compression to reduce file size (default: True).
        mean_x_samples: Optional mean data array for additional saving (NumPy) with shape [soilsnow, lat, lon].
        std_x_samples : Optional std data array for additional saving (NumPy) with shape [soilsnow, lat, lon].
    Raises:
        ValueError: If input array shape is invalid or coordinates length mismatch.
        OSError: If save path is invalid or permission denied.
    """
    # Validate input array type and shape
    if not isinstance(x_samples, np.ndarray):
        raise ValueError(f"x_samples must be numpy.ndarray, got {type(x_samples)}")
    if len(x_samples.shape) != 4:
        raise ValueError(f"x_samples must have shape [batch, soilsnow, lat, lon], got {x_samples.shape}")

    # Extract dimension sizes
    batch_size, n_soilsnow, n_lat, n_lon = x_samples.shape

    if is_convert_to_mass:
        # depth [0.0175, 0.0451] are bottom boundaries, so thicknesses are [0.0175, 0.0276]
        coeffs = np.array([17.5, 27.6]).reshape(1, 2, 1, 1)
        x_samples = x_samples * coeffs
        if mean_x_samples is not None:
            mean_x_samples = mean_x_samples * np.array([17.5, 27.6]).reshape(2, 1, 1)
        if std_x_samples is not None:
            std_x_samples = std_x_samples * np.array([17.5, 27.6]).reshape(2, 1, 1)
        var_units = "kg/m2"
    else:
        var_units = "m3/m3"

    # Set default coordinates
    lat_coords = np.arange(n_lat, dtype=np.float32) if lat_coords is None else np.array(lat_coords, dtype=np.float32)
    lon_coords = np.arange(n_lon, dtype=np.float32) if lon_coords is None else np.array(lon_coords, dtype=np.float32)

    # Validate coordinate lengths
    if len(lat_coords) != n_lat:
        raise ValueError(f"lat_coords length ({len(lat_coords)}) mismatch with lat dimension ({n_lat})")
    if len(lon_coords) != n_lon:
        raise ValueError(f"lon_coords length ({len(lon_coords)}) mismatch with lon dimension ({n_lon})")

    # Set default soil/snow layer names
    soilsnow_names = [f"soil_{i}" for i in range(n_soilsnow)] if soilsnow_names is None else soilsnow_names
    if len(soilsnow_names) != n_soilsnow:
        raise ValueError(f"soilsnow_names length ({len(soilsnow_names)}) mismatch with soilsnow dimension ({n_soilsnow})")

    # Define compression encoding (with _FillValue to override xarray's NaN default)
    encoding = {"zlib": True, "complevel": 4, "_FillValue": -1e36} if compress else {"_FillValue": -1e36}

    # Build data variables dict (core soil moisture data + optional mean/std)
    data_vars = {
        var_name: (
            [time_dim_name, "soilsnow", "lat", "lon"],
            x_samples,
            {
                "long_name": "Liquid water content in soil",
                "units": var_units,
                "missing_value": -1e36,
                "comment": "-1e36 values represent ocean areas with no soil moisture data"
            }
        )
    }

    # Add mean variable if provided
    if mean_x_samples is not None:
        data_vars["f_wliq_soisno_mean"] = (
            ["soilsnow", "lat", "lon"],
            mean_x_samples,
            {
                "long_name": "Mean of sampled liquid water content in soil",
                "units": var_units,
                "missing_value": -1e36,
                "comment": "Mean calculated over the sample batch dimension"
            }
        )

    # Add std variable if provided
    if std_x_samples is not None:
        data_vars["f_wliq_soisno_std"] = (
            ["soilsnow", "lat", "lon"],
            std_x_samples,
            {
                "long_name": "Standard deviation of sampled liquid water content in soil",
                "units": var_units,
                "missing_value": -1e36,
                "comment": "Standard deviation calculated over the sample batch dimension"
            }
        )

    # Create xarray Dataset with standard metadata
    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            time_dim_name: np.arange(batch_size, dtype=np.int32),
            "soilsnow": soilsnow_names,
            "lat": (["lat"], lat_coords, {"long_name": "Latitude" , "units": "degrees_north"}),
            "lon": (["lon"], lon_coords, {"long_name": "Longitude", "units": "degrees_east" })
        },
        attrs={
            "title": "Diffusion Model Sampled Soil Moisture Data (China Grid)",
            "source": "Diffusion Model Simulation",
            "history": f"Created on {os.popen('date').read().strip()}",
        }
    )

    # Create save directory if not exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Save to NetCDF file
    try:
        encodings = {var_name: encoding}
        if mean_x_samples is not None:
            encodings["f_wliq_soisno_mean"] = encoding
        if std_x_samples is not None:
            encodings["f_wliq_soisno_std"] = encoding
        ds.to_netcdf(save_path, encoding=encodings)
        print(f"✅ Saved sampled data to: {save_path}")
        print(f"   - Data shape: {x_samples.shape} | Compression: {compress}")
    except OSError as e:
        raise OSError(f"Failed to save NetCDF file: {e}")
    finally:
        ds.close()  # Release resources


# ============================================================================
# data for normalize && denormalize
# ============================================================================

def zscore_norm(data, mean_vals, std_vals, clip=None):
    norm_data = (data - mean_vals) / std_vals
    if clip is not None:
        norm_data = np.clip(norm_data, -clip, clip)
    return norm_data

def zscore_denorm(norm_data, mean_vals, std_vals):
    orig_data = norm_data * std_vals + mean_vals
    return orig_data

# ============================================================================
# function to draw soil moisture
# ============================================================================

def plot_soil_map(
    axes: plt.Axes,
    data: np.ndarray,
    lat_coords: np.ndarray,
    lon_coords: np.ndarray,
    title: str,
    cmap: str = "YlGnBu",
    var_name: str = "Soil Moisture",
    vmin: float = 0.0,
    vmax: float = 1.0,
    ocean_color: str = "lightgray",
    add_coastlines: bool = True,
    add_borders: bool = True,
) -> None:
    """
    Basic function to plot a single 2D soil moisture map on given axes (core logic).

    Args:
        axes: Matplotlib axes with cartopy projection (ccrs.PlateCarree recommended).
        data: 2D array [lat, lon] (soil moisture data, NaN for ocean areas).
        lat_coords: 1D array [lat] (latitude in degrees_north).
        lon_coords: 1D array [lon] (longitude in degrees_east).
        title: Subplot title.
        cmap: Colormap name (default: YlGnBu for soil moisture).
        var_name: Variable name for colorbar label (default: Soil Moisture).
        vmin: Minimum value of color scale (default: 0.0).
        vmax: Maximum value of color scale (default: 1.0).
        ocean_color: Color for NaN (ocean) areas (default: lightgray).
        add_coastlines: Whether to add coastlines (default: True).
        add_borders: Whether to add country borders (default: True).
    Raises:
        ValueError: If data is not 2D or coordinates mismatch data dimensions.
    """
    # Validate input
    if len(data.shape) != 2:
        raise ValueError(f"Data must be 2D [lat, lon], got {data.shape}")
    n_lat, n_lon = data.shape
    if len(lat_coords) != n_lat or len(lon_coords) != n_lon:
        raise ValueError(
            f"Coordinate mismatch: lat_coords({len(lat_coords)}) vs data lat({n_lat}), "
            f"lon_coords({len(lon_coords)}) vs data lon({n_lon})"
        )

    # Set map extent
    axes.set_extent([lon_coords.min(), lon_coords.max(), lat_coords.min(), lat_coords.max()], crs=ccrs.PlateCarree())

    # Add geographic features
    if add_coastlines:
        axes.coastlines(resolution='10m', linewidth=0.8, color='black')
    if add_borders:
        axes.add_feature(cfeature.BORDERS, linewidth=0.6, color='gray')
    axes.add_feature(cfeature.OCEAN, color=ocean_color, alpha=0.8)
    axes.add_feature(cfeature.LAND, color='white', alpha=0.1)

    # Plot data using pcolormesh for continuous colorbar
    lon_grid, lat_grid = np.meshgrid(lon_coords, lat_coords)
    # Mask NaN values with a masked array for proper handling
    data_masked = np.ma.masked_invalid(data)
    contour = axes.pcolormesh(
        lon_grid, lat_grid, data_masked,
        cmap=cmap, vmin=vmin, vmax=vmax,
        transform=ccrs.PlateCarree(),
        shading='auto'
    )

    # Add title and colorbar
    if title is not None:
        axes.set_title(title, fontsize=11, pad=8)
    cbar_label = f"{var_name} (m³/m³)" if var_name else ""
    cbar = axes.figure.colorbar(
        contour, ax=axes, shrink=0.8, pad=0.05,
        orientation='vertical', label=cbar_label
    )
    cbar.ax.tick_params(labelsize=9)

    # Add grid lines
    gridlines = axes.gridlines(
        crs=ccrs.PlateCarree(), draw_labels=True,
        linewidth=0.5, color='gray', alpha=0.5, linestyle='--'
    )
    gridlines.right_labels = False  # 隐藏右侧经度标签
    gridlines.top_labels = False    # 隐藏上侧纬度标签
    gridlines.left_labels = True    # 显示左侧纬度标签
    gridlines.bottom_labels = True  # 显示下侧经度标签

    axes.spines['top'].set_visible(False)
    axes.spines['right'].set_visible(False)
    axes.spines['left'].set_visible(False)
    axes.spines['bottom'].set_visible(False)


def plot_soil_batch(
    axes_flat: list,
    data: np.ndarray,
    lat_coords: np.ndarray,
    lon_coords: np.ndarray,
    titil: list,
    cmap: str = "YlGnBu",
    var_name: str = "Soil Moisture",
    vmin: float = 0.0,
    vmax: float = 1.0,
    ocean_color: str = "lightgray",
    add_coastlines: bool = True,
    add_borders: bool = True,
    share_colorbar: bool = True,
    simplify_grid_labels: bool = True,
    n_cols: int = 4
) -> None:
    """
    Batch plot soil moisture maps by calling plot_soil_map for each axis.
    Input data is fixed as [batch, lat, lon], axes are provided from outer layer (flattened).

    Args:
        axes_flat: Flattened list of matplotlib axes (cartopy projection required).
        data: 3D array [batch, lat, lon] (batch of soil moisture data).
        lat_coords: 1D array [lat] (latitude in degrees_north).
        lon_coords: 1D array [lon] (longitude in degrees_east).
        title: subplot title
        cmap: Colormap name (default: YlGnBu).
        var_name: Variable name for colorbar label (default: Soil Moisture).
        vmin: Minimum value of color scale (default: 0.0).
        vmax: Maximum value of color scale (default: 1.0).
        ocean_color: Color for NaN (ocean) areas (default: lightgray).
        add_coastlines: Whether to add coastlines (default: True).
        add_borders: Whether to add country borders (default: True).
        share_colorbar: Whether to share colorbar among subplots (default: True).
        simplify_grid_labels: Whether to simplify grid labels for subplots (default: True).
        n_cols: Number of columns in subplot grid (used for grid label simplification).
    """
    # Validate input
    if len(data.shape) != 3:
        raise ValueError(f"Data must be 3D [batch, lat, lon], got {data.shape}")
    batch_size, n_lat, n_lon = data.shape

    if len(axes_flat) < batch_size:
        raise ValueError(f"Axes count({len(axes_flat)}) must be >= batch size({batch_size})")

    # Precompute contour for shared colorbar (use first subplot's data to create colorbar)
    shared_contour = None
    if share_colorbar and batch_size > 0:
        lon_grid, lat_grid = np.meshgrid(lon_coords, lat_coords)
        shared_contour = axes_flat[0].contourf(
            lon_grid, lat_grid, data[0],
            levels=np.linspace(vmin, vmax, 21),
            cmap=cmap, vmin=vmin, vmax=vmax,
            extend='both', transform=ccrs.PlateCarree()
        )

    # Iterate over batch and plot each subplot
    for idx in range(batch_size):
        # Extract single 2D data slice [lat, lon]
        single_data = data[idx]
        ax = axes_flat[idx]

        # Call basic plotting function
        plot_soil_map(
            axes=ax,
            data=single_data,
            lat_coords=lat_coords,
            lon_coords=lon_coords,
            title=titil,
            cmap=cmap,
            var_name=var_name,
            vmin=vmin,
            vmax=vmax,
            ocean_color=ocean_color,
            add_coastlines=add_coastlines,
            add_borders=add_borders,
        )

    # Hide unused axes (if axes count > batch size)
    for idx in range(batch_size, len(axes_flat)):
        axes_flat[idx].axis('off')

    print(f"✅ Batch plot completed: {batch_size} subplots drawn")


def animate_soil(
    x_serial,
    label_serial,
    path_save,
    suptitle,
    extent_list,
    vmin=None,
    vmax=None
    ) -> None:

    """Draw a GIF animation of soil moisture maps over time using Matplotlib.
    Args:
        x_serial: 3D array [time, lat, lon] of soil moisture data (NaN for ocean).
        label_serial: List of time labels corresponding to each frame (length must match x_serial's time dimension).
        path_save: Full path to save the generated GIF (e.g., "./soil_moisture_animation.gif").
        suptitle: Overall title for the animation.
        extent_list: List of [lon_start, lon_end, lat_start, lat_end] defining the spatial extent of the map.
        vmin: Minimum value for color scale (optional, default: min of x_serial).
        vmax: Maximum value for color scale (optional, default: max of x_serial).
    Raises:
        ValueError: If input data shapes are invalid or label length mismatch.
        OSError: If save path is invalid or permission denied.
    """

    nframes = x_serial.shape[0]
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.suptitle(suptitle, fontsize=14, fontweight='bold')
    plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)

    im = ax.imshow(
        x_serial[0],
        extent=extent_list,
        cmap='YlGnBu',
        norm=norm,
        aspect='auto'
    )

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, label='Soil Moisture')

    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude' , fontsize=12)
    ax.set_xticks(np.linspace(extent_list[0], extent_list[1], 10))
    ax.set_yticks(np.linspace(extent_list[2], extent_list[3], 10))
    ax.tick_params(axis='x', rotation=45)

    time_text = ax.text(
        0.02, 0.98, '',
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
    )

    def update(frame_idx):
        im.set_data(x_serial[frame_idx])
        time_text.set_text(f"Time: {label_serial[frame_idx]}")
        im.set_clim(vmin, vmax)
        return [im, time_text, cbar]

    ani = animation.FuncAnimation(
        fig=fig,
        func=update,
        frames=nframes,
        interval=1000,  # 1 fps
        blit=False,
        repeat=True,
        cache_frame_data=False
    )

    ani.save(
        path_save,
        writer='pillow',
        fps=1,
        dpi=100
    )
    plt.close(fig)
    print(f"Save gif to path: {path_save}")


# ============================================================================
# CoLM Data Assimilation Utilities
# ============================================================================

def weight_soil_layers(x, depth=[0.0175, 0.0451]):
    """Depth-weighted average of soil layers. Input: [B, 2, H, W] -> [B, 1, H, W]
    depth gives the bottom boundary of each layer: [0.0175, 0.0451] means
    layer 0: 0 -> 0.0175 m (thickness = 0.0175 m)
    layer 1: 0.0175 -> 0.0451 m (thickness = 0.0276 m)
    Weights are proportional to layer thickness.
    """
    # thickness of each layer (bottom boundary minus top boundary of each layer)
    t0 = depth[0]  # 0.0175 m
    t1 = depth[1] - depth[0]  # 0.0451 - 0.0175 = 0.0276 m
    w0 = t0 / (t0 + t1)
    w1 = t1 / (t0 + t1)
    x_weighted = x[:, 0] * w0 + x[:, 1] * w1
    return x_weighted.unsqueeze(1)


def apply_obs_mask(x_obs, mask_obs):
    """Extract valid observation values. Input: [B, C, H, W], mask: [H, W] -> [B, C, num_obs]"""
    B, C, H, W = x_obs.shape
    num_obs = mask_obs.sum().item()
    x_obs_flat = x_obs.reshape(B, C, H * W)
    mask_flat = mask_obs.reshape(1, 1, -1).repeat(B, C, 1)
    x_obs_masked_flat = x_obs_flat[mask_flat]
    return x_obs_masked_flat.reshape(B, C, num_obs)


def map_vector2grid(vec, mask_obs):
    """Map 1D observation vector to 2D EASE grid.

    Args:
        vec: 1D array [num_obs] or 2D array [B, num_obs] or [1, num_obs]
        mask_obs: 2D bool/numpy array [H_obs, W_obs], True at observation cells
    Returns:
        grid: 2D array [H_obs, W_obs] with NaN at non-observation cells
    """
    if vec is None or mask_obs is None:
        return None
    # Average over batch dims if needed
    if vec.ndim == 3:
        vec = vec.mean(axis=(0, 1))  # [num_obs]
    elif vec.ndim == 2:
        vec = vec.mean(axis=0)  # [num_obs]
    H, W = mask_obs.shape
    grid = np.full((H, W), np.nan)
    grid[mask_obs] = vec.flatten()
    return grid


def operator_obs(x, mask_obs, obs_grid_rel):
    """Soil moisture observation operator: weighted soil layers + bilinear interpolation + mask."""
    x_input = weight_soil_layers(x)
    x_obs = torch.nn.functional.grid_sample(
        x_input, obs_grid_rel.unsqueeze(0).repeat(x_input.shape[0], 1, 1, 1),
        mode='bilinear', align_corners=True)
    return apply_obs_mask(x_obs, mask_obs)


def compute_mask_x_from_obs(mask_obs, grid_model_to_ease, model_size):
    """Generate model-grid mask via the *adjoint* (VJP) of the bilinear
    observation operator.

    A model cell is marked valid iff at least one observation interpolates
    from it (bilinear weight > 0). Nearest-neighbour sampling cannot express
    this: when the model grid is coarser than the EASE grid (e.g. 0.5° vs
    36 km SMAP), it masks out roughly half of the contributing cells
    (verified numerically), and those cells then receive zero score
    gradient through ``apply_mask_score``.

    Args:
        mask_obs: Observation mask on EASE grid [H_ease, W_ease], 1=valid, 0=invalid
        grid_model_to_ease: Forward mapping grid [H_ease, W_ease, 2]
        model_size: Model grid size, int (square) or (H_mod, W_mod) tuple

    Returns:
        mask_x: Model grid mask [H_mod, W_mod], float 0/1
    """
    H_mod, W_mod = (model_size, model_size) if isinstance(model_size, int) else model_size
    x2d = torch.zeros(1, 1, H_mod, W_mod, device=grid_model_to_ease.device,
                      dtype=grid_model_to_ease.dtype, requires_grad=True)
    x_obs = torch.nn.functional.grid_sample(
        x2d, grid_model_to_ease.unsqueeze(0),
        mode='bilinear', align_corners=True)
    grad_out = (mask_obs > 0.5).to(dtype=grid_model_to_ease.dtype)[None, None]
    grad = torch.autograd.grad(x_obs, x2d, grad_outputs=grad_out)[0]
    return (grad > 0)[0, 0].float()


def read_obs_grid(obs_file: str, lat_coords: np.ndarray, lon_coords: np.ndarray, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
    """Reads observational grid data from a NetCDF file and generates relative coordinate grid.

    Args:
        obs_file: Path to the NetCDF file containing observational data.
        lat_coords: Latitude coordinates of the model grid [lat]
        lon_coords: Longitude coordinates of the model grid [lon]
        device: Device to place the output tensor on

    Returns:
        Tuple of (lon_global_ease, lat_global_ease, lon_region_ease, lat_region_ease, ease_grid_rel, ease_grid_rel_rev):
            - ease_grid_rel: model -> EASE grid for grid_sample [H_ease, W_ease, 2]
            - ease_grid_rel_rev: EASE -> model grid for grid_sample [H_mod, W_mod, 2]
    """
    with xr.open_dataset(obs_file) as ds:
        lat_global_ease = ds["latitude"].values
        lon_global_ease = ds["longitude"].values

    lat_min, lat_max = lat_coords.min(), lat_coords.max()
    lon_min, lon_max = lon_coords.min(), lon_coords.max()
    lat_mask = (lat_global_ease >= lat_min) & (lat_global_ease <= lat_max)
    lon_mask = (lon_global_ease >= lon_min) & (lon_global_ease <= lon_max)
    lat_region_ease = lat_global_ease[lat_mask]
    lon_region_ease = lon_global_ease[lon_mask]

    # NOTE: negate y to match image coord (grid_sample: y=-1=top, y=+1=bottom)
    ease_region_lat_rel = -(2 * (lat_region_ease - lat_min) / (lat_max - lat_min) - 1)
    ease_region_lon_rel = 2 * (lon_region_ease - lon_min) / (lon_max - lon_min) - 1
    ease_region_lon_mesh, ease_region_lat_mesh = np.meshgrid(ease_region_lon_rel, ease_region_lat_rel)
    ease_grid_rel_raw = np.stack([ease_region_lon_mesh, ease_region_lat_mesh], axis=-1)
    ease_grid_rel = torch.tensor(ease_grid_rel_raw, dtype=torch.float32, device=device, requires_grad=False)

    # Reverse grid: EASE -> model for grid_sample
    # For each model cell (i_mod, j_mod), compute corresponding EASE normalized coords
    y_mod_norm = 2 * (lat_max - lat_coords) / (lat_max - lat_min) - 1  # [-1, 1]
    x_mod_norm = 2 * (lon_coords - lon_min) / (lon_max - lon_min) - 1  # [-1, 1]
    y_mod_mesh, x_mod_mesh = np.meshgrid(y_mod_norm, x_mod_norm, indexing='ij')
    ease_grid_rel_rev_raw = np.stack([x_mod_mesh, y_mod_mesh], axis=-1)
    ease_grid_rel_rev = torch.tensor(ease_grid_rel_rev_raw, dtype=torch.float32, device=device, requires_grad=False)

    return lon_global_ease, lat_global_ease, lon_region_ease, lat_region_ease, ease_grid_rel, ease_grid_rel_rev


def load_anomaly_sp_dataset_from_array(
    opt,
    x_ensemble: np.ndarray,
    dir_obs: str, month: int, day: int,
    lat_coords, lon_coords,
    mean_x: Optional[np.ndarray] = None,
    std_x: Optional[np.ndarray] = None,
    is_daily: bool = True,
    logger: logging.Logger = None,
    normalize_anomaly: bool = True,
    sub_clim: bool = True,
) -> tuple:
    """Load ensemble data from a numpy array instead of a file, compute anomaly, and return Dataset.

    Equivalent to load_anomaly_sp_dataset but accepts an in-memory array,
    bypassing the NetCDF file read. This is used when ensemble data arrives
    via socket (Fortran -> Python) rather than from disk.

    When subtract_clim=True (default), the climatology is subtracted to form
    the anomaly (x - model_clim). When False, raw physical values are used
    directly (clim_data returned as zeros so downstream +clim is a no-op).

    When normalize_anomaly=True (default), the (anomaly) data is z-score
    normalized using its sample mean/std. When False, the data is used
    directly (mean_x=0, std_x=1).

    Args:
        opt: Configuration dictionary
        x_ensemble: Ensemble data array, shape [nens, nlayer, nlat, nlon]
        dir_obs: Base observation directory for climatology
        month, day: Date for climatology lookup
        lat_coords, lon_coords: Coordinates to crop climatology to assimilation region
        mean_x: Deprecated, ignored.
        std_x: Deprecated, ignored.
        is_daily: Use daily climatology (day 001-366) instead of monthly (month 01-12)
        logger: Logger instance
        normalize_anomaly: If True (default), apply z-score normalisation to the data.
                           If False, use the data directly without scaling.
        subtract_clim: If True (default), train on anomaly (x - model_clim).
                       If False, train on raw physical values directly.

    Returns:
        (trainset, clim_data, raw_clip_bound): same as load_anomaly_sp_dataset
    """
    # 1. Process ensemble data (NaN handling, mask)
    x_ensemble = x_ensemble.astype(np.float32)
    x_ensemble[x_ensemble < 0.0] = np.nan
    mask_nan = np.isnan(x_ensemble[0, 0])
    raw_clip_bound = (np.nanmin(x_ensemble), np.nanmax(x_ensemble))
    x_ensemble_t = torch.nan_to_num(torch.from_numpy(x_ensemble), nan=0.0).float()

    # 2. Load and crop climatology
    if sub_clim:
        clim_data = load_colm_clim(
            dir_obs=dir_obs,
            month=month,
            day=day,
            lat_coords=lat_coords,
            lon_coords=lon_coords,
            is_daily=is_daily,
            is_model_grid=True,
            logger=logger,
        )
        clim_data_t = torch.nan_to_num(torch.from_numpy(clim_data), nan=0.0).float()
    else:
        # Direct assimilation: no climatology — return zeros so downstream
        # `+ model_clim` steps become no-ops. Same shape [C, lat, lon] as
        # the anomaly-mode clim_data (no batch dim), so downstream
        # `f2p_mean - model_clim` keeps the [C, lat, lon] layout.
        clim_data_t = torch.zeros_like(x_ensemble_t[0])

    # 3. Compute anomaly: x - model_clim, NaN -> 0
    x_anomaly = torch.nan_to_num(x_ensemble_t - clim_data_t, nan=0.0)

    # 4. Create Dataset with anomaly data
    #    When normalize_anomaly=True: z-score normalise using sample mean/std
    #    When normalize_anomaly=False: use raw values directly (mean_x=0, std_x=1)
    #    path_clim controls whether climatology-based normalisation is used;
    #    set to None to skip climatology normalisation entirely.
    trainset = Dataset_CoLMh2o(
        opt=opt,
        dir_data=None,
        x0=x_anomaly,
        mask_nan=mask_nan,
        path_clim=None,
        use_sample_mean_std=normalize_anomaly,
    )

    return trainset, clim_data_t.numpy(), raw_clip_bound

def load_anomaly_sp_dataset_from_array(
    opt,
    x_ensemble: np.ndarray,
    dir_obs: str, month: int, day: int,
    lat_coords, lon_coords,
    is_daily: bool = True,
    logger: logging.Logger = None,
    sub_clim: bool = True,
) -> tuple:
    """Load ensemble data from an in-memory array, compute anomaly, and return Dataset.

    The ensemble arrives as a numpy array (via socket, Fortran -> Python).
    When sub_clim=True (default), climatology is subtracted to form the
    anomaly (x - model_clim); when False, raw physical values are used
    directly (clim_data returned as zeros so downstream `+ model_clim` is a no-op).
    The (anomaly) data is z-score normalized using its sample mean/std.

    Args:
        opt: Configuration dictionary
        x_ensemble: Ensemble data array, shape [nens, nlayer, nlat, nlon]
        dir_obs: Base observation directory for climatology
        month, day: Date for climatology lookup
        lat_coords, lon_coords: Coordinates to crop climatology to assimilation region
        is_daily: Use daily climatology (day 001-366) instead of monthly (month 01-12)
        logger: Logger instance
        sub_clim: If True (default), train on anomaly (x - model_clim).
                  If False, train on raw physical values directly.

    Returns:
        (trainset, clim_data, raw_clip_bound):
            - trainset: Dataset instance with anomaly data (x - model_clim)
            - clim_data: Cropped climatology as numpy array (for later reconstruction)
            - raw_clip_bound: (raw_min, raw_max) of raw data before anomaly, for post-sampling clip
    """
    # 1. Process ensemble data (NaN handling, mask)
    x_ensemble = x_ensemble.astype(np.float32)
    x_ensemble[x_ensemble < 0.0] = np.nan
    mask_nan = np.isnan(x_ensemble[0, 0])
    raw_clip_bound = (np.nanmin(x_ensemble), np.nanmax(x_ensemble))
    x_ensemble_t = torch.nan_to_num(torch.from_numpy(x_ensemble), nan=0.0).float()

    # 2. Load and crop climatology
    if sub_clim:
        clim_data = load_colm_clim(
            dir_obs=dir_obs,
            month=month,
            day=day,
            lat_coords=lat_coords,
            lon_coords=lon_coords,
            is_daily=is_daily,
            is_model_grid=True,
            logger=logger,
        )
        clim_data_t = torch.nan_to_num(torch.from_numpy(clim_data), nan=0.0).float()
    else:
        # Direct assimilation: no climatology — return zeros so downstream
        # `+ model_clim` steps become no-ops. Same shape [C, lat, lon] as
        # the anomaly-mode clim_data (no batch dim), so downstream
        # `f2p_mean - model_clim` keeps the [C, lat, lon] layout.
        clim_data_t = torch.zeros_like(x_ensemble_t[0])

    # 3. Compute anomaly: x - model_clim, NaN -> 0
    x_anomaly = torch.nan_to_num(x_ensemble_t - clim_data_t, nan=0.0)

    # 4. Create Dataset with anomaly data (z-score normalized by sample mean/std)
    trainset = Dataset_CoLMh2o(
        opt=opt,
        x0=x_anomaly,
        mask_nan=mask_nan,
        use_sample_mean_std=True,
    )

    return trainset, clim_data_t.numpy(), raw_clip_bound


def read_obs_raw(obs_path, var_name):
    """Read raw data from SMAP NetCDF. Returns (lat, lon, ii, jj, data, valid_min, valid_max)."""
    with xr.open_dataset(obs_path, decode_timedelta=False) as ds:
        lat_obs = ds["lat"].values
        lon_obs = ds["lon"].values
        ii_obs = ds["ii"].values
        jj_obs = ds["jj"].values
        data_obs = ds[var_name].values
        valid_min = ds[var_name].attrs.get('valid_min', -np.inf)
        valid_max = ds[var_name].attrs.get('valid_max', np.inf)
    return lat_obs, lon_obs, ii_obs, jj_obs, data_obs, valid_min, valid_max


def filter_obs_by_region(lat_obs, lon_obs, ii_obs, jj_obs, data_obs,
                         valid_min, valid_max, lat_min, lat_max, lon_min, lon_max):
    """Filter observations by spatial region and valid range."""
    mask_spatial = (lat_obs >= lat_min) & (lat_obs <= lat_max) & \
                   (lon_obs >= lon_min) & (lon_obs <= lon_max)
    mask_valid = (data_obs >= valid_min) & (data_obs <= valid_max) & np.isfinite(data_obs)
    mask = mask_spatial & mask_valid
    return lat_obs[mask], lon_obs[mask], ii_obs[mask], jj_obs[mask], data_obs[mask]


def load_obs(
    obs_path: str,
    var_name: str,
    lat_coords: np.ndarray,
    lon_coords: np.ndarray,
    lat_global_ease: np.ndarray,
    lon_global_ease: np.ndarray,
    logger: logging.Logger
) -> np.ndarray:
    """Load SMAP observation data onto regional EASE grid. Returns [H_out, W_out]."""
    lat_min, lat_max = lat_coords.min(), lat_coords.max()
    lon_min, lon_max = lon_coords.min(), lon_coords.max()

    lat_obs, lon_obs, ii_obs, jj_obs, data_obs, valid_min, valid_max = \
        read_obs_raw(obs_path, var_name)
    lat_obs, lon_obs, ii_obs, jj_obs, data_obs = \
        filter_obs_by_region(lat_obs, lon_obs, ii_obs, jj_obs, data_obs,
                             valid_min, valid_max, lat_min, lat_max, lon_min, lon_max)

    logger.info(f"Loaded observations: obs_path={obs_path}, valid_obs_count={len(data_obs)}")

    grid = np.full((len(lat_global_ease), len(lon_global_ease)), np.nan, dtype=np.float32)
    grid[ii_obs, jj_obs] = data_obs
    idx_lat = np.where((lat_global_ease >= lat_min) & (lat_global_ease <= lat_max))[0]
    idx_lon = np.where((lon_global_ease >= lon_min) & (lon_global_ease <= lon_max))[0]
    obs_2d = grid[np.ix_(idx_lat, idx_lon)]
    return obs_2d


def load_obs_clim(
    source: str,
    dir_obs: str,
    month: int,
    day: int,
    lat_coords: np.ndarray,
    lon_coords: np.ndarray,
    is_daily: bool = False,
    var_name: str = "soil_moisture",
    logger: logging.Logger = None,
) -> np.ndarray:
    """Load observation climatology data on EASE grid.

    Args:
        source: Climatology source type ('SMAP' or 'OF')
        dir_obs: Base observation directory
        month, day: Date for climatology lookup
        lat_coords, lon_coords: Regional coordinates for cropping
        is_daily: Use daily climatology (day 001-366) instead of monthly (month 01-12)
        var_name: Variable name in the NetCDF file
        logger: Logger instance

    Returns:
        Climatology data cropped to region, shape [H_out, W_out]
    """
    clim_path = generate_clim_path(dir_obs, source, month, day, is_daily)
    lat_min, lat_max = lat_coords.min(), lat_coords.max()
    lon_min, lon_max = lon_coords.min(), lon_coords.max()

    with xr.open_dataset(clim_path, decode_timedelta=False) as ds:
        lat_ease = ds["lat"].values
        lon_ease = ds["lon"].values
        data_clim = ds[var_name].values  # [H_ease, W_ease]

    idx_lat = np.where((lat_ease >= lat_min) & (lat_ease <= lat_max))[0]
    idx_lon = np.where((lon_ease >= lon_min) & (lon_ease <= lon_max))[0]
    clim_crop = data_clim[np.ix_(idx_lat, idx_lon)]
    if logger:
        logger.info(f"Loaded {source} climatology: {clim_path}, shape={clim_crop.shape}")
    return clim_crop


def load_colm_clim(
    dir_obs: str,
    month: int,
    day: int,
    lat_coords: np.ndarray,
    lon_coords: np.ndarray,
    is_daily: bool = True,
    is_model_grid: bool = False,
    logger: logging.Logger = None,
) -> np.ndarray:
    """Load CoLM climatology data on model grid.

    Args:
        dir_obs: Base observation directory
        month, day: Date for climatology lookup
        lat_coords, lon_coords: Regional coordinates for cropping
        is_daily: Use daily climatology (day 001-366) instead of monthly (month 01-12)
        is_model_grid: If True, climatology has 2 soil layers [2, lat, lon]; if False, has [lat, lon]
        logger: Logger instance

    Returns:
        Climatology data cropped to region, shape [2, lat, lon] if is_model_grid else [lat, lon]
    """
    clim_path = generate_clim_path(dir_obs, 'CoLM', month, day, is_daily, is_model_grid=is_model_grid)
    if logger:
        logger.info(f"Loading CoLM climatology: {clim_path}, is_model_grid={is_model_grid}")

    lat_min, lat_max = lat_coords.min(), lat_coords.max()
    lon_min, lon_max = lon_coords.min(), lon_coords.max()

    with xr.open_dataset(clim_path, decode_timedelta=False) as ds:
        clim_lat = ds["lat"].values
        clim_lon = ds["lon"].values
        data_clim = ds["soil_moisture"].values  # [2, lat, lon] or [lat, lon]

    lat_idx = np.where((clim_lat >= lat_min) & (clim_lat <= lat_max))[0]
    lon_idx = np.where((clim_lon >= lon_min) & (clim_lon <= lon_max))[0]
    lat_axis = 1 if is_model_grid else 0
    if is_model_grid:
        clim_crop = data_clim[np.ix_([0, 1], lat_idx, lon_idx)]  # [2, lat, lon]
    else:
        clim_crop = data_clim[np.ix_(lat_idx, lon_idx)]  # [lat, lon]

    # Flip lat axis if the cropped climatology ordering doesn't match
    # the model grid ordering (e.g. clim file is S→N but model is N→S).
    clim_lat_crop = clim_lat[lat_idx]
    model_descending = lat_coords[0] > lat_coords[-1]
    clim_ascending = clim_lat_crop[0] < clim_lat_crop[-1]
    if (model_descending and clim_ascending) or (not model_descending and not clim_ascending):
        clim_crop = np.flip(clim_crop, axis=lat_axis).copy()

    return clim_crop


def read_colm_namelist(nml_path: str, logger: logging.Logger) -> dict:
    """Read CoLM Fortran namelist file and extract configuration.

    Args:
        nml_path: Path to the Fortran namelist file
        logger: Logger instance

    Returns:
        Dictionary containing extracted configuration values
    """
    try:
        nml_data = f90nml.read(nml_path)
        nml_colm_loc = nml_data['nl_colm']
        config = {
            "case_name": nml_colm_loc['DEF_CASE_NAME'],
            "dir_output": nml_colm_loc['DEF_dir_output'],
            "SERVER_PORT": nml_colm_loc['DEF_DA_Diff_port'],
            "size_ens": nml_colm_loc['DEF_DA_ENS_NUM'],
            "dir_obs": nml_colm_loc['DEF_DA_obsdir'],
            "lat_st": nml_colm_loc['DEF_domain']['edgen'],
            "lat_ed": nml_colm_loc['DEF_domain']['edges'],
            "lon_st": nml_colm_loc['DEF_domain']['edgew'],
            "lon_ed": nml_colm_loc['DEF_domain']['edgee'],
            "soil_depths": [0.0175, 0.0451]
        }
        config["dir_hist"] = os.path.join(config["dir_output"], config["case_name"], "history")
        config["obs_grid_file"] = os.path.join(config["dir_obs"], "grid/SMAP_L2_36km.nc")
        os.makedirs(config["dir_hist"], exist_ok=True)
        logger.info(f"Successfully read namelist: CASE_NAME={config['case_name']}, history directory={config['dir_hist']}")
        return config
    except Exception as e:
        logger.error(f"Failed to read namelist: {str(e)}", exc_info=True)
        raise


def generate_clim_path(
    dir_obs: str,
    clim_type: str,
    month: int,
    day: int,
    is_daily: bool,
    is_model_grid: bool = False
) -> str:
    """Generate climatology file path for O-F, SMAP, or CoLM climatology.

    Args:
        dir_obs: Base observation directory (e.g. ".../SMAP_L2_SMP")
        clim_type: 'OF' for O-F, 'SMAP' for SMAP obs, 'CoLM' for model
        month: Month (1-12)
        day: Day of month (1-31)
        is_daily: Use daily climatology (day 001-366) instead of monthly (month 01-12)
        is_model_grid: Use model grid with 2 soil layers (CoLM only, default False)

    Returns:
        Full path to climatology file
    """
    # Use a non-leap year so day_of_year is consistent with the daily
    # climatology convention (Feb always 28 days); a leap year shifts
    # all dates after Feb 29 by one day.
    # Feb 29 (leap day) does not exist in a non-leap year: fall back to
    # Feb 28's day-of-year (059), the closest preceding climatology.
    if month == 2 and day == 29:
        day_of_year = 59
    else:
        day_of_year = datetime.datetime(2001, month, day).timetuple().tm_yday

    if clim_type == 'OF':
        subdir = "of_climatology_daily" if is_daily else "of_climatology"
        fname = f"SM_O_F_{day_of_year:03d}_clim.nc" if is_daily else f"SM_O_F_{month:02d}_clim.nc"
    elif clim_type == 'SMAP':
        subdir = "smap_climatology_daily" if is_daily else "smap_climatology"
        fname = f"SMAP_L2_SM_P_{day_of_year:03d}_clim.nc" if is_daily else f"SMAP_L2_SM_P_{month:02d}_clim.nc"
    elif clim_type == 'CoLM':
        if is_model_grid:
            subdir = "colm_climatology_model_grid_daily" if is_daily else "colm_climatology_model_grid"
        else:
            subdir = "colm_climatology_daily" if is_daily else "colm_climatology"
        fname = f"CoLM_SM_{day_of_year:03d}_clim.nc" if is_daily else f"CoLM_SM_{month:02d}_clim.nc"
    else:
        raise ValueError(f"Unknown clim_type: {clim_type}")

    return os.path.join(dir_obs, "SMAP_L2_SMP", subdir, fname)


def init_logger(p_is_master: bool) -> logging.Logger:
    """Initialize logger for CoLM data assimilation.

    Args:
        p_is_master: Whether this is the master process

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger("colm_diffusion_da")
    if p_is_master:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] [%(levelname)s] %(message)s",
            handlers=[logging.StreamHandler()]
        )
    else:
        logger.addHandler(logging.NullHandler())
    return logger
