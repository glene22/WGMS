import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
from RGI_Regions import RGI_REGIONS

# ==== Paths ====
nc_path = "/home/glene/luna/CPOM/glene/PostDoc/Applications/WGMS/Stage_2/wgms-amce-2025-02b/global-gridded/global-gridded-annual-glacier-mass-change.nc4"
out_dir = "data_explore"
os.makedirs(out_dir, exist_ok=True)

# ==== Style constants ====
BAR_ALPHA = 0.5
BAR_POS_COLOR = "powderblue"
BAR_NEG_COLOR = "indianred"
FILL_ALPHA = 0.5
LINE_ZERO_STYLE = dict(color="grey", lw=0.6, linestyle="--")
ERR_STYLE = dict(ecolor="grey", lw=0.5)
SMALL_FONTSIZE = 7

# ==== Load dataset ====
ds = xr.open_dataset(nc_path)
mwe_var = "glacier_mass_change_mwe"
uncert_mwe_var = "uncertainty_mwe"
gt_var = "glacier_mass_change_gt"
uncert_gt_var = "uncertainty_gt"
area_var = "glacier_area_km2"

# Restrict time
ds = ds.sel(time=slice("2000", "2024"))
years_all = ds.time.dt.year.values

# ==== Figure layout ====
ncols = 3
nrows = 6  # number of region rows below the global panel
fig = plt.figure(figsize=(12, 17))

# +2 rows because the global panel takes TWO rows
# Make the top two rows a bit taller with height_ratios
gs = gridspec.GridSpec(
    nrows + 2, ncols, figure=fig,
    height_ratios=[1, 1] + [1] * nrows
)

# Keep track of all secondary (bar) axes to set a common y-limit later
bar_axes = []
max_bar_abs_ylim = 0.0  # will update to a global symmetric limit

def set_ticks(ax, ax2, years):
    """Compact but readable ticks on small panels."""
    start = int(years.min())
    end = int(years.max())
    xticks = np.arange((start // 5) * 5, end + 1, 5)
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(x) for x in xticks], fontsize=SMALL_FONTSIZE)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(axis="y", labelsize=SMALL_FONTSIZE)
    ax2.tick_params(axis="y", labelsize=SMALL_FONTSIZE)

def update_global_bar_limit(mean_mwe, mean_unc_mwe):
    """Compute symmetric y-limit candidate from mean ± 1.96*unc and update tracker."""
    global max_bar_abs_ylim
    upper = (mean_mwe + mean_unc_mwe * 1.96).max().item()
    lower = (mean_mwe - mean_unc_mwe * 1.96).min().item()
    max_bar_abs_ylim = max(max_bar_abs_ylim, float(np.ceil(1.1 * max(abs(upper), abs(lower)))))

# ------------------------
# Global plot (two rows tall, half-col 1 → half-col 3)
# ------------------------
print("Processing: GLOBAL")

try:
    # Matplotlib ≥3.4
    gs_top = gs[0:2, :].subgridspec(1, ncols * 2)
except AttributeError:
    # Fallback for older Matplotlib
    gs_top = gridspec.GridSpecFromSubplotSpec(1, ncols * 2, subplot_spec=gs[0:2, :])

# spans half of col 1 to half of col 3 -> indices 1:5 out of 0..5
ax_global = fig.add_subplot(gs_top[0, 1:5])

area_glob = ds[area_var]
mean_mwe_g = (ds[mwe_var] * area_glob).sum(dim=["lat", "lon"]) / area_glob.sum(dim=["lat", "lon"])
mean_unc_mwe_g = (ds[uncert_mwe_var] * area_glob).sum(dim=["lat", "lon"]) / area_glob.sum(dim=["lat", "lon"])
annual_gt_g = ds[gt_var].sum(dim=["lat", "lon"])
annual_unc_gt_g = ds[uncert_gt_var].sum(dim=["lat", "lon"])
cumulative_gt_g = annual_gt_g.cumsum(dim="time")
years_g = ds.time.dt.year.values

# Left axis: cumulative mass change line + envelope
ax_global.plot(years_g, cumulative_gt_g.values, color="black", lw=1)
ax_global.fill_between(
    years_g,
    (cumulative_gt_g - annual_unc_gt_g.cumsum(dim="time")).values,
    (cumulative_gt_g + annual_unc_gt_g.cumsum(dim="time")).values,
    color="lightgrey", alpha=FILL_ALPHA
)
ax_global.set_ylabel("Cumulative Mass Change (Gt)")
ax_global.set_xlabel("Year")
ax_global.set_title("Global Glacier Mass Change (2000–2024)", fontsize=12)

# Right axis: bars of annual mass change (m w.e./yr) + errors
ax2g = ax_global.twinx()
colors_g = [BAR_POS_COLOR if float(v) > 0 else BAR_NEG_COLOR for v in mean_mwe_g.values]
ax2g.bar(
    years_g, mean_mwe_g.values,
    yerr=(mean_unc_mwe_g.values * 1.96),
    color=colors_g, alpha=BAR_ALPHA, edgecolor="grey",
    linewidth=0.5, capsize=2, error_kw=ERR_STYLE
)
ax2g.axhline(0, **LINE_ZERO_STYLE)
ax2g.set_ylabel("Annual Mass Change (m w.e./yr)")

# Ticks for the global panel (slightly larger)
start_g, end_g = int(years_g.min()), int(years_g.max())
xticks_g = np.arange((start_g // 5) * 5, end_g + 1, 5)
ax_global.set_xticks(xticks_g)
ax_global.set_xticklabels([str(x) for x in xticks_g], fontsize=9)
ax_global.yaxis.set_major_locator(MaxNLocator(nbins=5))
ax2g.yaxis.set_major_locator(MaxNLocator(nbins=5))

# record bar axis and candidate ylim
bar_axes.append(ax2g)
update_global_bar_limit(mean_mwe_g, mean_unc_mwe_g)

# ------------------------
# Regional plots (start after the two global rows)
# ------------------------
for idx, (region_name, (lat_min, lat_max, lon_min, lon_max)) in enumerate(RGI_REGIONS.items()):
    row = idx // ncols + 2  # +2 because rows 0–1 are the tall global panel
    col = idx % ncols
    ax = fig.add_subplot(gs[row, col])
    print(f"Processing: {region_name}")

    ds_reg = ds.sel(lat=slice(lat_max, lat_min), lon=slice(lon_min, lon_max))
    # If there is no valid data, hide this subplot
    if ds_reg[mwe_var].count().item() == 0:
        ax.set_visible(False)
        continue

    years = ds_reg.time.dt.year.values
    area = ds_reg[area_var]
    mean_mwe = (ds_reg[mwe_var] * area).sum(dim=["lat", "lon"]) / area.sum(dim=["lat", "lon"])
    mean_unc_mwe = (ds_reg[uncert_mwe_var] * area).sum(dim=["lat", "lon"]) / area.sum(dim=["lat", "lon"])
    annual_gt = ds_reg[gt_var].sum(dim=["lat", "lon"])
    annual_unc_gt = ds_reg[uncert_gt_var].sum(dim=["lat", "lon"])
    cumulative_gt = annual_gt.cumsum(dim="time")

    # Left axis: cumulative mass change
    ax.plot(years, cumulative_gt.values, color="black", lw=1)
    ax.fill_between(
        years,
        (cumulative_gt - annual_unc_gt.cumsum(dim="time")).values,
        (cumulative_gt + annual_unc_gt.cumsum(dim="time")).values,
        color="lightgrey", alpha=FILL_ALPHA
    )

    # Right axis: bars + errors
    ax2 = ax.twinx()
    colors = [BAR_POS_COLOR if float(v) > 0 else BAR_NEG_COLOR for v in mean_mwe.values]
    ax2.bar(
        years, mean_mwe.values,
        yerr=(mean_unc_mwe.values * 1.96),
        color=colors, alpha=BAR_ALPHA, edgecolor="grey",
        linewidth=0.5, capsize=2, error_kw=ERR_STYLE
    )
    ax2.axhline(0, **LINE_ZERO_STYLE)

    # Title and compact ticks
    ax.set_title(region_name, fontsize=9)
    set_ticks(ax, ax2, years)

    # Small stats box
    ax.text(
        0.02, 0.02,
        f"{annual_gt.mean().item():+.1f} Gt/yr\n{cumulative_gt[-1].item():+.0f} Gt",
        transform=ax.transAxes,
        fontsize=SMALL_FONTSIZE,
        va="bottom", ha="left",
        bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=1)
    )

    # Track axes & candidate y-limit for bars
    bar_axes.append(ax2)
    update_global_bar_limit(mean_mwe, mean_unc_mwe)

# ------------------------
# Harmonise bar y-limits across ALL panels
# ------------------------
for ax2 in bar_axes:
    ax2.set_ylim(-max_bar_abs_ylim, max_bar_abs_ylim)

plt.tight_layout()
outfile = os.path.join(out_dir, "global_plus_regions_timeseries.png")
plt.savefig(outfile, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved figure to {outfile}")
