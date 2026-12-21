import zipfile
from pathlib import Path

source = Path("backend/models/cbam_resnet_model.pth/cbam_resnet_model")
output = Path("backend/models/cbam_resnet_model_fixed.pth")

print("Checking model files...")

if not source.exists():
    print("ERROR: Model folder not found.")
    print("Expected path:")
    print(source)
    exit()

print("Model folder found!")
print("Creating .pth file...")

with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as z:

    for file in source.rglob("*"):

        if file.is_file():

            relative_path = file.relative_to(source)

            z.write(file, relative_path)

print()
print("DONE!")
print("Created:")
print(output)