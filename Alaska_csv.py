import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from RGI_Regions import RGI_REGIONS  # Import the dictionary

# --- USER SETTINGS ---
nc_path = "/home/glene/luna/CPOM/glene/PostDoc/Applications/WGMS/Stage_2/wgms-amce-2025-02b/global-gridded/global-gridded-annual-glacier-mass-change.nc4"
var = "glacier_mass_change_mwe"
start_year = "2000"
end_year = "2024"
highlight_region = "Alaska"
out_path = "data_explore/league_table_mass_change.png"

# --- LOAD DATA ---
ds = xr.open_dataset(nc_path)
data = ds[var].sel(time=slice(start_year, end_year))

# --- CALCULATE MEAN FOR EACH REGION ---
results = []
for region, (lat_min, lat_max, lon_min, lon_max) in RGI_REGIONS.items():
    # Slice data to bounding box
    subset = data.sel(lat=slice(lat_max, lat_min), lon=slice(lon_min, lon_max))
    # Mean annual mass change (m w.e./yr)
    mean_val = float(subset.mean().values)
    results.append((region, mean_val))

# --- SORT RESULTS ---
results.sort(key=lambda x: x[1], reverse=True)
regions, values = zip(*results)

# --- PLOT ---
colors = ["steelblue" if r == highlight_region else "firebrick" for r in regions]

fig, ax = plt.subplots(figsize=(8, 8))
ax.barh(regions, values, color=colors, edgecolor="grey", linewidth=0.8)
ax.invert_yaxis()
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Mean Annual Mass Change (m w.e./yr)")
ax.set_title(f"RGI Region League Table ({start_year}–{end_year})\nHighlight: {highlight_region}")

plt.tight_layout()
plt.savefig(out_path, dpi=150)
plt.close()

print(f"League table saved to: {out_path}")
