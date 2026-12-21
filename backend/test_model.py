import torch

from model import ResNet_CBAM

MODEL_PATH = "models/cbam_resnet_model.pth.zip"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

print("Creating model...")

model = ResNet_CBAM(num_classes=2)

print("Loading trained weights...")

state_dict = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(state_dict)

model = model.to(device)

model.eval()

print("SUCCESS!")
print("CBAM ResNet model loaded successfully.")