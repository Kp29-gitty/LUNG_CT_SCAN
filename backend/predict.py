import torch
from PIL import Image
from torchvision import transforms

from model import ResNet_CBAM


# -----------------------------
# Configuration
# -----------------------------

MODEL_PATH = "models/cbam_resnet_model.pth.zip"
IMAGE_PATH = "test_images/1.jpg"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# -----------------------------
# Load model
# -----------------------------

print("Loading model...")

model = ResNet_CBAM(num_classes=2)

state_dict = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(state_dict)

model = model.to(device)
model.eval()

print("Model loaded successfully.")


# -----------------------------
# Image preprocessing
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])


# -----------------------------
# Load image
# -----------------------------

print("Loading image...")

image = Image.open(IMAGE_PATH).convert("RGB")

image_tensor = transform(image)

# Add batch dimension
image_tensor = image_tensor.unsqueeze(0)

image_tensor = image_tensor.to(device)


# -----------------------------
# Prediction
# -----------------------------

print("Running prediction...")

with torch.no_grad():

    output = model(image_tensor)

    probabilities = torch.softmax(output, dim=1)

    prediction = torch.argmax(
        probabilities,
        dim=1
    ).item()

    confidence = probabilities[0][prediction].item() * 100


# -----------------------------
# Result
# -----------------------------

labels = {
    0: "ABNORMAL",
    1: "NORMAL"
}

result = labels[prediction]

print()
print("==============================")
print("       PREDICTION RESULT")
print("==============================")
print("Prediction :", result)
print("Confidence :", f"{confidence:.2f}%")
print("==============================")