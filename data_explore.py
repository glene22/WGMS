import xarray as xr

# Path to your file
nc_path = "/home/glene/luna/CPOM/glene/PostDoc/Applications/WGMS/Stage_2/wgms-amce-2025-02b/global-gridded/global-gridded-annual-glacier-mass-change.nc4"

# Open with xarray
ds = xr.open_dataset(nc_path)

print(ds)
