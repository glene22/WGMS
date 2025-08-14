from zipfile import ZipFile
from pathlib import Path
import shutil

base_dir = Path("/home/glene/luna/CPOM/glene/PostDoc/Applications/WGMS/Stage_2")
to_delete_dir = base_dir / "to_be_deleted"
to_delete_dir.mkdir(exist_ok=True)

# Step 1: Extract the main zip
main_zip = base_dir / "Dussaillant_etal_2025_datasets.zip"
with ZipFile(main_zip, 'r') as zip_ref:
    zip_ref.extractall(base_dir)
print(f"Extracted: {main_zip}")
shutil.move(str(main_zip), to_delete_dir / main_zip.name)  # move instead of delete

# Keep track of processed zips
processed = set()

# Step 2: Keep extracting zips until there are none left
while True:
    zips = [
        z for z in base_dir.rglob("*.zip")
        if z.resolve() not in processed and to_delete_dir not in z.parents
    ]
    if not zips:
        break
    for z in zips:
        extract_dir = z.parent
        with ZipFile(z, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        print(f"Extracted: {z}")
        processed.add(z.resolve())
        shutil.move(str(z), to_delete_dir / z.name)  # move instead of delete
