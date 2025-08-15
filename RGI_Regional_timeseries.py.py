# ==== 1) INPUTS ====
import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.ticker import MaxNLocator
from RGI_Regions import RGI_REGIONS

# Paths
nc_path = "/home/glene/luna/CPOM/glene/PostDoc/Applications/WGMS/Stage_2/wgms-amce-2025-02b/global-gridded/global-gridded-annual-glacier-mass-change.nc4"
out_dir = "data_explore"
os.makedirs(out_dir, exist_ok=True)

# Style constants
BAR_ALPHA = 0.5
BAR_POS_COLOR = "powderblue"
BAR_NEG_COLOR = "indianred"
FILL_ALPHA = 0.5
LINE_ZERO_STYLE = dict(color="grey", lw=0.6, linestyle="--")
ERR_STYLE = dict(ecolor="grey", lw=0.5)
SMALL_FONTSIZE = 7

# NetCDF variables
mwe_var = "glacier_mass_change_mwe"
uncert_mwe_var = "uncertainty_mwe"   # assumed 1σ
gt_var = "glacier_mass_change_gt"
uncert_gt_var = "uncertainty_gt"     # assumed 1σ
area_var = "glacier_area_km2"

# Load dataset and time slice
ds = xr.open_dataset(nc_path).sel(time=slice("2000", "2024"))

# ==== 2) ANALYSIS ====
fig = plt.figure(figsize=(12, 17))
gs = gridspec.GridSpec(8, 3, figure=fig)
bar_axes = []

# --- Global panel ---
ax_g = fig.add_subplot(gs[0:2, 0:3])

# NOTE (area-weighted means, why): weighting by glacier area prevents small glaciers
# having the same influence as large glaciers on the mean rate.
area_glob = ds[area_var]
mean_mwe_g = (ds[mwe_var] * area_glob).sum(("lat", "lon")) / area_glob.sum(("lat", "lon"))
mean_unc_mwe_g = (ds[uncert_mwe_var] * area_glob).sum(("lat", "lon")) / area_glob.sum(("lat", "lon"))
annual_gt_g = ds[gt_var].sum(("lat", "lon"))
annual_unc_gt_g = ds[uncert_gt_var].sum(("lat", "lon"))
cumulative_gt_g = annual_gt_g.cumsum("time")

# NOTE (cumulative uncertainty): OG style shades ± cumulative sum of annual 1σ uncertainties.
# Statistically stricter option is sqrt(sum of variances): np.sqrt((annual_unc_gt_g**2).cumsum("time"))
ax_g.plot(ds.time.dt.year, cumulative_gt_g.values, color="black", lw=1)
ax_g.fill_between(
    ds.time.dt.year,
    (cumulative_gt_g - annual_unc_gt_g.cumsum("time")).values,
    (cumulative_gt_g + annual_unc_gt_g.cumsum("time")).values,
    color="lightgrey", alpha=FILL_ALPHA
)
ax_g.set_ylabel("Cumulative Mass Change (Gt)")
ax_g.set_xlabel("Year")
ax_g.set_title("Global Glacier Mass Change (2000-2024)", fontsize=12)


# Right axis: bars (±1σ error bars)
ax2g = ax_g.twinx()
colors_g = [BAR_POS_COLOR if float(v) > 0 else BAR_NEG_COLOR for v in mean_mwe_g.values]
ax2g.bar(
    ds.time.dt.year, mean_mwe_g.values,
    yerr=mean_unc_mwe_g.values,    # <-- 1σ (no *1.96)
    color=colors_g, alpha=BAR_ALPHA, edgecolor="grey",
    linewidth=0.5, capsize=2, error_kw=ERR_STYLE
)
ax2g.axhline(0, **LINE_ZERO_STYLE)
ax2g.set_ylabel("Annual Mass Change (m w.e./yr)")
ax2g.set_ylim(-1.5, 0.5)  # <-- right y-axis limits for global plot


# Global ticks
years_g = ds.time.dt.year
xticks_g = np.arange((years_g.min()//5)*5, years_g.max()+1, 5)
ax_g.set_xticks(xticks_g)
ax_g.set_xticklabels([str(x) for x in xticks_g], fontsize=9)
ax_g.yaxis.set_major_locator(MaxNLocator(nbins=5))
ax2g.yaxis.set_major_locator(MaxNLocator(nbins=5))
bar_axes.append(ax2g)

# --- Regions ---
for idx, (region, (lat_min, lat_max, lon_min, lon_max)) in enumerate(RGI_REGIONS.items()):
    row, col = idx // 3 + 2, idx % 3
    if row >= 8:
        break
    ax = fig.add_subplot(gs[row, col])

    reg = ds.sel(lat=slice(lat_max, lat_min), lon=slice(lon_min, lon_max))
    if reg[mwe_var].count() == 0:
        ax.set_visible(False)
        continue

    area = reg[area_var]
    mean_mwe = (reg[mwe_var] * area).sum(("lat", "lon")) / area.sum(("lat", "lon"))
    mean_unc = (reg[uncert_mwe_var] * area).sum(("lat", "lon")) / area.sum(("lat", "lon"))
    annual_gt = reg[gt_var].sum(("lat", "lon"))
    annual_unc_gt = reg[uncert_gt_var].sum(("lat", "lon"))
    cumulative_gt = annual_gt.cumsum("time")

    # Left axis: cumulative with ± cumulative 1σ (OG)
    ax.plot(reg.time.dt.year, cumulative_gt.values, color="black", lw=1)
    ax.fill_between(
        reg.time.dt.year,
        (cumulative_gt - annual_unc_gt.cumsum("time")).values,
        (cumulative_gt + annual_unc_gt.cumsum("time")).values,
        color="lightgrey", alpha=FILL_ALPHA
    )

    # Right axis: bars (±1σ)
    ax2 = ax.twinx()
    colors = [BAR_POS_COLOR if float(v) > 0 else BAR_NEG_COLOR for v in mean_mwe.values]
    ax2.bar(
        reg.time.dt.year, mean_mwe.values,
        yerr=mean_unc.values,      # <-- 1σ (no *1.96)
        color=colors, alpha=BAR_ALPHA, edgecolor="grey",
        linewidth=0.5, capsize=2, error_kw=ERR_STYLE
    )
    ax2.axhline(0, **LINE_ZERO_STYLE)

    # Title and ticks
    ax.set_title(region, fontsize=9)
    years = reg.time.dt.year
    xticks = np.arange((years.min()//5)*5, years.max()+1, 5)
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(x) for x in xticks], fontsize=SMALL_FONTSIZE)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(axis="y", labelsize=SMALL_FONTSIZE)
    ax2.tick_params(axis="y", labelsize=SMALL_FONTSIZE)

    # Stats box
    ax.text(
        0.02, 0.02,
        f"{annual_gt.mean().item():+.1f} Gt/yr\n{cumulative_gt[-1].item():+.0f} Gt",
        transform=ax.transAxes,
        fontsize=SMALL_FONTSIZE,
        va="bottom", ha="left",
        bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=1)
    )

    bar_axes.append(ax2)

ax2g.set_ylim(-1.5, 0.5)  # global
for ax in bar_axes[1:]:
    ax.set_ylim(-2.5, 2.5)  # all regions

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "global_plus_regions_timeseries.png"), dpi=300, bbox_inches="tight")
plt.close()

# 2-D map: average area over time, then plot
area2d = ds[area_var].mean("time")          # (lat, lon)
plt.figure(figsize=(10, 5))
area2d.plot(cmap="Blues", cbar_kwargs={'label': 'Glacier area (km²)'})
plt.title("Glacier Area (time-mean)")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "glacier_area_mean_map.png"), dpi=300)
plt.close()
