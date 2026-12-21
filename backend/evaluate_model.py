import os

import torch
from PIL import Image
from torchvision import transforms

from model import ResNet_CBAM


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/cbam_resnet_model.pth.zip"

DATASET_PATH = "evaluation_data"


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading model...")

model = ResNet_CBAM(num_classes=2)

state_dict = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)

model = model.to(device)

model.eval()

print("Model loaded successfully.")


# ============================================================
# PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])


# ============================================================
# LABELS
# ============================================================

labels = {
    0: "abnormal",
    1: "normal"
}


# ============================================================
# METRIC COUNTERS
# ============================================================

true_positive = 0
true_negative = 0
false_positive = 0
false_negative = 0

total = 0
correct = 0


# ============================================================
# PROCESS DATASET
# ============================================================

for actual_label in ["abnormal", "normal"]:

    folder = os.path.join(
        DATASET_PATH,
        actual_label
    )

    if not os.path.exists(folder):

        print(
            f"ERROR: Folder not found: {folder}"
        )

        continue


    print()
    print(
        f"Processing {actual_label} images..."
    )


    for filename in os.listdir(folder):

        filepath = os.path.join(
            folder,
            filename
        )


        # ----------------------------------------
        # Ignore unsupported files
        # ----------------------------------------

        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue


        try:

            # ------------------------------------
            # Load image
            # ------------------------------------

            image = Image.open(
                filepath
            ).convert("RGB")


            # ------------------------------------
            # Preprocess
            # ------------------------------------

            image_tensor = transform(
                image
            )

            image_tensor = image_tensor.unsqueeze(0)

            image_tensor = image_tensor.to(device)


            # ------------------------------------
            # Prediction
            # ------------------------------------

            with torch.no_grad():

                output = model(
                    image_tensor
                )

                prediction = torch.argmax(
                    output,
                    dim=1
                ).item()


            predicted_label = labels[
                prediction
            ]


            # ------------------------------------
            # Update metrics
            # ------------------------------------

            total += 1


            if predicted_label == actual_label:

                correct += 1


            if (
                actual_label == "abnormal"
                and predicted_label == "abnormal"
            ):

                true_positive += 1


            elif (
                actual_label == "normal"
                and predicted_label == "normal"
            ):

                true_negative += 1


            elif (
                actual_label == "normal"
                and predicted_label == "abnormal"
            ):

                false_positive += 1


            elif (
                actual_label == "abnormal"
                and predicted_label == "normal"
            ):

                false_negative += 1


        except Exception as e:

            print(
                f"Error processing {filename}: {e}"
            )


# ============================================================
# CALCULATE METRICS
# ============================================================

if total == 0:

    print()
    print("No images found.")

    exit()


accuracy = (
    correct / total
) * 100


precision = (
    true_positive /
    (true_positive + false_positive)
    * 100
    if (true_positive + false_positive) > 0
    else 0
)


recall = (
    true_positive /
    (true_positive + false_negative)
    * 100
    if (true_positive + false_negative) > 0
    else 0
)


specificity = (
    true_negative /
    (true_negative + false_positive)
    * 100
    if (true_negative + false_positive) > 0
    else 0
)


f1 = (
    2 * precision * recall /
    (precision + recall)
    if (precision + recall) > 0
    else 0
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print()
print("=" * 50)
print("           MODEL EVALUATION RESULTS")
print("=" * 50)

print(
    f"Total Images     : {total}"
)

print(
    f"Correct          : {correct}"
)

print(
    f"Incorrect        : {total - correct}"
)

print()

print(
    f"Accuracy         : {accuracy:.2f}%"
)

print(
    f"Precision        : {precision:.2f}%"
)

print(
    f"Recall           : {recall:.2f}%"
)

print(
    f"Specificity      : {specificity:.2f}%"
)

print(
    f"F1 Score         : {f1:.2f}%"
)

print()

print("Confusion Matrix")
print("---------------------------")

print(
    f"True Positive    : {true_positive}"
)

print(
    f"True Negative    : {true_negative}"
)

print(
    f"False Positive   : {false_positive}"
)

print(
    f"False Negative   : {false_negative}"
)

print("=" * 50)