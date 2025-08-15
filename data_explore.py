#!/usr/bin/env python3
"""
Anomaly map (m w.e.): chosen YEAR minus baseline mean, for a chosen RGI region.

Interactive usage:
    python anomaly_map.py

Or specify directly:
    python anomaly_map.py --region "Caucasus & Middle East" --year 201417
    python anomaly_map.py --region "South Asia West" --year 1987 --baseline 2000 2015
"""

import os
import argparse
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from RGI_Regions import RGI_REGIONS  # {name: (lat_min, lat_max, lon_min, lon_max)}

# ==== Paths ====
NC_PATH = "/home/glene/luna/CPOM/glene/PostDoc/Applications/WGMS/Stage_2/wgms-amce-2025-02b/global-gridded/global-gridded-annual-glacier-mass-change.nc4"
OUT_DIR = "data_explore"
os.makedirs(OUT_DIR, exist_ok=True)

# ==== Variables ====
MWE_VAR  = "glacier_mass_change_mwe"
AREA_VAR = "glacier_area_km2"  # optional mask (area > 0)

# -------------------------
# Helpers
# -------------------------
def subset_region(ds, lat_min, lat_max, lon_min, lon_max):
    """Subset by lat/lon bounds handling ascending/descending coordinate order."""
    lat = ds["lat"]; lon = ds["lon"]
    # Latitude slice
    lat_slice = slice(lat_max, lat_min) if lat[0] > lat[-1] else slice(lat_min, lat_max)
    # Longitude slice
    lon_slice = slice(lon_max, lon_min) if lon[0] > lon[-1] else slice(lon_min, lon_max)
    return ds.sel(lat=lat_slice, lon=lon_slice)

def ensure_2d_lat_lon(da):
    """
    Make sure DataArray is 2-D (lat, lon).
    - If 'time' remains: take mean over time if len>1, else drop.
    - Squeeze any other singleton dims; error if extra dims have len>1.
    - Finally transpose to ('lat','lon').
    """
    # Handle time
    if "time" in da.dims:
        if da.sizes["time"] > 1:
            da = da.mean("time", keep_attrs=True)
        else:
            da = da.isel(time=0, drop=True)

    # Squeeze any singleton dims (except lat/lon)
    for d in list(da.dims):
        if d not in ("lat", "lon") and da.sizes[d] == 1:
            da = da.isel({d: 0}, drop=True)

    # Check for unexpected extra dims
    extra = [d for d in da.dims if d not in ("lat", "lon")]
    if len(extra) > 0:
        sizes = {d: int(da.sizes[d]) for d in extra}
        raise ValueError(f"Unexpected extra dims in anomaly: {extra} with sizes {sizes}")

    # Order for plotting
    if set(("lat", "lon")).issubset(da.dims):
        da = da.transpose("lat", "lon")
    else:
        raise ValueError(f"Expected 'lat' and 'lon' in dims, got {da.dims}")

    return da

def compute_year_mean(da, year):
    """Mean of all timesteps within the chosen calendar year."""
    year_slice = da.sel(time=slice(f"{year}-01-01", f"{year}-12-31"))
    if "time" not in year_slice.dims or year_slice.sizes.get("time", 0) == 0:
        raise ValueError(f"No data for year {year} in the selected region.")
    return year_slice.mean("time", skipna=True)

def compute_baseline_mean(da, start, end):
    """Mean across the full baseline period (inclusive years)."""
    bstart, bend = sorted((start, end))
    base_slice = da.sel(time=slice(f"{bstart}-01-01", f"{bend}-12-31"))
    if "time" not in base_slice.dims or base_slice.sizes.get("time", 0) == 0:
        raise ValueError(f"No data in baseline window {bstart}-{bend}.")
    return base_slice.mean("time", skipna=True)

def compute_anomaly(ds, year, baseline_start, baseline_end, var=MWE_VAR, mask_with_area=True):
    """
    Returns anomaly (2D, lat x lon): mean(value within YEAR) - mean(baseline window).
    Robust to multiple timesteps per year and stray singleton dims.
    """
    da = ds[var]

    da_year = compute_year_mean(da, year)
    da_base = compute_baseline_mean(da, baseline_start, baseline_end)

    # Anomaly
    anom = da_year - da_base

    # Optional glacier mask
    if mask_with_area and AREA_VAR in ds:
        anom = anom.where(ds[AREA_VAR] > 0)

    # Ensure strictly 2-D lat/lon
    anom = ensure_2d_lat_lon(anom)

    # Final finite-data check
    if not np.isfinite(anom.values).any():
        raise ValueError(f"No finite anomaly values for {year} in the selected region.")

    return anom

def auto_limits_symmetric(vals, pct=98):
    """Symmetric color limits around zero using a robust percentile."""
    if not np.isfinite(vals).any():
        return -1.0, 1.0
    vmax = float(np.nanpercentile(np.abs(vals), pct))
    if vmax == 0:
        vmax = float(np.nanmax(np.abs(vals)) or 1.0)
    return -vmax, vmax

def plot_anomaly_map(anom, region_name, year, baseline_start, baseline_end, bounds, outfile):
    lat_min, lat_max, lon_min, lon_max = bounds

    # Color limits
    vmin, vmax = auto_limits_symmetric(anom.values, pct=98)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.pcolormesh(
        anom["lon"].values,
        anom["lat"].values,
        anom.values,
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
        shading="auto",
        rasterized=True,
    )

    # Axis bounds
    ax.set_xlim(min(lon_min, lon_max), max(lon_min, lon_max))
    ax.set_ylim(min(lat_min, lat_max), max(lat_min, lat_max))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(
        f"{region_name} — {year} anomaly (m w.e.)\n"
        f"relative to {baseline_start}–{baseline_end} mean",
        fontsize=11
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("m w.e.")
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)

    plt.tight_layout()
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved map to {outfile}")

def parse_args():
    ap = argparse.ArgumentParser(description="Plot a year-minus-baseline anomaly map for a chosen RGI region.")
    ap.add_argument("--nc", default=NC_PATH, help="Path to NetCDF.")
    ap.add_argument("--region", choices=list(RGI_REGIONS.keys()), help="RGI region name.")
    ap.add_argument("--year", type=int, help="Target year (e.g., 2014).")
    ap.add_argument("--baseline", nargs=2, type=int, metavar=("START", "END"),
                    default=(2000, 2015), help="Baseline period (inclusive). Default: 2000 2015")
    ap.add_argument("--out", default=OUT_DIR, help="Output directory.")
    return ap.parse_args()

def interactive_choose(prompt, options):
    print(prompt)
    for i, opt in enumerate(options, 1):
        print(f"  [{i}] {opt}")
    while True:
        s = input("Enter number: ").strip()
        if s.isdigit() and 1 <= int(s) <= len(options):
            return options[int(s) - 1]
        print("Invalid choice, try again.")

def choose_year_interactive(ds):
    years_av = np.unique(ds.time.dt.year.values.astype(int))
    if len(years_av) > 30:
        print(f"Available years: {years_av[:10]} ... {years_av[-10:]}")
    else:
        print(f"Available years: {years_av}")
    while True:
        try:
            year = int(input("Choose a year: ").strip())
            if year in years_av:
                return year
        except ValueError:
            pass
        print("Invalid year, try again.")

# -------------------------
# Main
# -------------------------
def main():
    args = parse_args()
    ds = xr.open_dataset(args.nc)

    # Region selection
    region = args.region or interactive_choose("Choose an RGI region:", list(RGI_REGIONS.keys()))
    bounds = RGI_REGIONS[region]

    # Year selection
    year = args.year or choose_year_interactive(ds)
    bstart, bend = sorted(args.baseline)

    # Subset dataset to region
    ds_reg = subset_region(ds, *bounds)

    # Try compute anomaly; if interactive and year fails, allow repick
    while True:
        try:
            anom = compute_anomaly(ds_reg, year, bstart, bend, var=MWE_VAR, mask_with_area=True)
            break
        except ValueError as e:
            print(e)
            if args.year is not None:
                raise
            print("Try another year available in this dataset.")
            year = choose_year_interactive(ds_reg)

    # Output path
    os.makedirs(args.out, exist_ok=True)
    safe_region = region.replace(" ", "_").replace("/", "-")
    outfile = os.path.join(args.out, f"anomaly_{safe_region}_{year}_vs_{bstart}-{bend}.png")

    # Plot
    plot_anomaly_map(anom, region, year, bstart, bend, bounds, outfile)

if __name__ == "__main__":
    main()
