import os
import io
import uuid
import json
from datetime import datetime
from urllib.parse import urlsplit

import torch
import cv2
import numpy as np

from PIL import Image
from typing import List



from fastapi import (
    FastAPI,
    File,
    UploadFile,
    HTTPException,
    Request
)

from fastapi.middleware.cors import CORSMiddleware

from fastapi.staticfiles import StaticFiles

from torchvision import transforms

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as ReportImage,
    Table,
    TableStyle,
    PageBreak
)

from model import ResNet_CBAM

from schemas import (
    PredictionResponse,
    AnalysisResponse
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/cbam_resnet_model.pth.zip"

RESULTS_FOLDER = "results"
HISTORY_FILE = "history.json"
MAX_HISTORY = 5

os.makedirs(
    RESULTS_FOLDER,
    exist_ok=True
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Lung CT Scan Analysis API",
    description=(
        "AI-powered Lung CT abnormality "
        "classification using CBAM ResNet"
    ),
    version="1.0.0"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ============================================================
# STATIC RESULTS
# ============================================================

app.mount(
    "/results",
    StaticFiles(
        directory=RESULTS_FOLDER
    ),
    name="results"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading CBAM ResNet model...")

model = ResNet_CBAM(
    num_classes=2
)

state_dict = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(
    state_dict
)

model = model.to(device)

model.eval()

print("Model loaded successfully.")


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(
        num_output_channels=3
    ),
    transforms.ToTensor()
])


# ============================================================
# LABELS
# ============================================================

labels = {
    0: "ABNORMAL",
    1: "NORMAL"
}


# ============================================================
# PROJECT PERFORMANCE
# ============================================================

MODEL_METRICS = {
    "accuracy": "90.91%",
    "precision": "84.62%",
    "recall": "100.00%",
    "specificity": "81.82%",
    "f1": "91.67%",
    "images": "22"
}



# ============================================================
# HISTORY FUNCTIONS — KEEP ONLY THE 5 MOST RECENT SCANS
# ============================================================

def _safe_remove_result_file(value):
    """Remove a generated result file only when it is inside RESULTS_FOLDER."""
    if not value:
        return

    try:
        # Accept either a URL or a filename/path.
        path_part = urlsplit(str(value)).path
        filename = os.path.basename(path_part)
        if not filename:
            return

        results_root = os.path.realpath(RESULTS_FOLDER)
        candidate = os.path.realpath(os.path.join(results_root, filename))

        if os.path.dirname(candidate) != results_root:
            return

        if os.path.isfile(candidate):
            os.remove(candidate)
    except OSError as exc:
        print(f"Could not remove old result file: {exc}")


def delete_history_assets(item):
    """Delete generated image, heatmap and report files for a discarded scan."""
    for key in ("original_url", "image_url", "heatmap_url", "report_url"):
        _safe_remove_result_file(item.get(key))

    # Older history records may not contain the original image URL.
    scan_id = item.get("id")
    if scan_id:
        _safe_remove_result_file(f"original_{scan_id}.jpg")
        _safe_remove_result_file(f"heatmap_{scan_id}.jpg")
        _safe_remove_result_file(f"lung_scan_report_{scan_id}.pdf")


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Could not read history file: {exc}")
        return []


def save_history(history):
    """Persist the newest five entries and delete files for older entries."""
    history = history if isinstance(history, list) else []
    retained = history[:MAX_HISTORY]
    discarded = history[MAX_HISTORY:]

    for old_item in discarded:
        delete_history_assets(old_item)

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(retained, file, indent=4)

    return retained


@app.on_event("startup")
def prune_history_on_startup():
    """Remove old stored history and generated files when the API starts."""
    existing_history = load_history()
    save_history(existing_history)

# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():

    return {
        "message": (
            "Lung CT Scan Analysis API is running"
        ),
        "status": "success"
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(device)
    }



# ============================================================
# ANALYSIS HISTORY
# ============================================================

@app.get("/history")
def get_history(request: Request):
    history = load_history()
    if len(history) > MAX_HISTORY:
        history = save_history(history)

    # Add a thumbnail URL for older entries that predate the image_url field.
    for item in history:
        scan_id = item.get("id")
        if not item.get("image_url") and scan_id:
            item["image_url"] = item.get("original_url") or (
                f"{request.base_url}results/original_{scan_id}.jpg"
            )

    return {
        "count": len(history),
        "limit": MAX_HISTORY,
        "history": history
    }


@app.get("/dashboard")
def get_dashboard():
    """Summary metrics for the five most recent retained analyses only."""
    history = load_history()
    if len(history) > MAX_HISTORY:
        history = save_history(history)

    normal_count = sum(
        1 for item in history if str(item.get("prediction", "")).upper() == "NORMAL"
    )
    abnormal_count = sum(
        1 for item in history if str(item.get("prediction", "")).upper() == "ABNORMAL"
    )
    latest = history[0] if history else None

    return {
        "retained_scans": len(history),
        "history_limit": MAX_HISTORY,
        "normal_count": normal_count,
        "abnormal_count": abnormal_count,
        "latest_prediction": latest.get("prediction") if latest else None,
        "latest_confidence": latest.get("confidence") if latest else None,
        "latest_timestamp": latest.get("timestamp") if latest else None,
        "scope": "Metrics are calculated from the five most recent retained scans."
    }


# ============================================================
# BASIC PREDICTION
# ============================================================

@app.post(
    "/predict",
    response_model=PredictionResponse
)
async def predict(
    file: UploadFile = File(...)
):

    if (
        not file.content_type
        or not file.content_type.startswith("image/")
    ):

        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file."
        )


    try:

        # ----------------------------------------------------
        # Read image
        # ----------------------------------------------------

        image_data = await file.read()

        image = Image.open(
            io.BytesIO(image_data)
        ).convert("RGB")


        # ----------------------------------------------------
        # Preprocess
        # ----------------------------------------------------

        image_tensor = transform(
            image
        )

        image_tensor = image_tensor.unsqueeze(0)

        image_tensor = image_tensor.to(device)


        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        with torch.no_grad():

            output = model(
                image_tensor
            )

            probabilities = torch.softmax(
                output,
                dim=1
            )

            prediction = torch.argmax(
                probabilities,
                dim=1
            ).item()

            confidence = (
                probabilities[
                    0
                ][prediction].item()
                * 100
            )


        abnormal_probability = (
            probabilities[0][0].item()
            * 100
        )

        normal_probability = (
            probabilities[0][1].item()
            * 100
        )


        result = labels[
            prediction
        ]


        return {

            "filename": file.filename,

            "prediction": result,

            "confidence": round(
                confidence,
                2
            ),

            "probabilities": {

                "abnormal": round(
                    abnormal_probability,
                    2
                ),

                "normal": round(
                    normal_probability,
                    2
                )

            },

            "message": (
                "Prediction completed successfully"
            )
        }


    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# ============================================================
# GRAD-CAM VARIABLES
# ============================================================

gradcam_activations = None

gradcam_gradients = None


# ============================================================
# FORWARD HOOK
# ============================================================

def forward_hook(
    module,
    input,
    output
):

    global gradcam_activations

    gradcam_activations = output


# ============================================================
# BACKWARD HOOK
# ============================================================

def backward_hook(
    module,
    grad_input,
    grad_output
):

    global gradcam_gradients

    gradcam_gradients = grad_output[0]


# ============================================================
# REGISTER GRAD-CAM HOOKS
# ============================================================

target_layer = model.resnet.layer4[-1]

target_layer.register_forward_hook(
    forward_hook
)

target_layer.register_full_backward_hook(
    backward_hook
)


# ============================================================
# GENERATE GRAD-CAM
# ============================================================

def generate_gradcam(
    image_tensor
):

    global gradcam_activations
    global gradcam_gradients


    gradcam_activations = None

    gradcam_gradients = None


    model.zero_grad()


    output = model(
        image_tensor
    )


    prediction = torch.argmax(
        output,
        dim=1
    ).item()


    target_score = output[
        0,
        prediction
    ]


    target_score.backward()


    activations = gradcam_activations

    gradients = gradcam_gradients


    if (
        activations is None
        or gradients is None
    ):

        raise RuntimeError(
            "Grad-CAM failed to capture activations or gradients."
        )


    weights = gradients.mean(
        dim=(2, 3),
        keepdim=True
    )


    cam = (
        weights * activations
    ).sum(
        dim=1,
        keepdim=True
    )


    cam = torch.relu(
        cam
    )


    cam = (
        cam.squeeze()
        .detach()
        .cpu()
        .numpy()
    )


    cam -= cam.min()


    if cam.max() != 0:

        cam /= cam.max()


    cam = cv2.resize(
        cam,
        (224, 224)
    )


    return cam, prediction


# ============================================================
# CREATE PDF REPORT
# ============================================================

def create_pdf_report(
    filename,
    prediction,
    confidence,
    abnormal_probability,
    normal_probability,
    original_path,
    heatmap_path,
    report_path
):

    # --------------------------------------------------------
    # PDF document
    # --------------------------------------------------------

    document = SimpleDocTemplate(

        report_path,

        pagesize=A4,

        rightMargin=40,

        leftMargin=40,

        topMargin=40,

        bottomMargin=40
    )


    # --------------------------------------------------------
    # Styles
    # --------------------------------------------------------

    styles = getSampleStyleSheet()

    title_style = styles[
        "Title"
    ]

    heading_style = styles[
        "Heading2"
    ]

    normal_style = styles[
        "BodyText"
    ]


    story = []


    # ========================================================
    # TITLE
    # ========================================================

    story.append(
        Paragraph(
            "LungScan AI",
            title_style
        )
    )

    story.append(
        Paragraph(
            "AI-Assisted CT Scan Analysis Report",
            heading_style
        )
    )

    story.append(
        Spacer(
            1,
            15
        )
    )


    # ========================================================
    # FILE INFORMATION
    # ========================================================

    story.append(
        Paragraph(
            "<b>Uploaded Image:</b> "
            f"{filename}",
            normal_style
        )
    )

    story.append(
        Spacer(
            1,
            10
        )
    )


    # ========================================================
    # PREDICTION
    # ========================================================

    story.append(
        Paragraph(
            "Analysis Result",
            heading_style
        )
    )


    result_data = [

        [
            "Prediction",
            prediction
        ],

        [
            "Confidence",
            f"{confidence:.2f}%"
        ],

        [
            "Abnormal Probability",
            f"{abnormal_probability:.2f}%"
        ],

        [
            "Normal Probability",
            f"{normal_probability:.2f}%"
        ]

    ]


    result_table = Table(
        result_data,
        colWidths=[
            2.5 * inch,
            2.5 * inch
        ]
    )


    result_table.setStyle(
        TableStyle([

            (
                "BACKGROUND",
                (0, 0),
                (0, -1),
                colors.lightgrey
            ),

            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),

            (
                "FONTNAME",
                (0, 0),
                (0, -1),
                "Helvetica-Bold"
            ),

            (
                "ALIGN",
                (1, 0),
                (1, -1),
                "CENTER"
            ),

            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),

            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                8
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                8
            )

        ])
    )


    story.append(
        result_table
    )


    story.append(
        Spacer(
            1,
            20
        )
    )


    # ========================================================
    # IMAGES
    # ========================================================

    story.append(
        Paragraph(
            "Visual Explanation",
            heading_style
        )
    )


    story.append(
        Spacer(
            1,
            10
        )
    )


    original_image = ReportImage(
        original_path,
        width=3.1 * inch,
        height=3.1 * inch
    )


    heatmap_image = ReportImage(
        heatmap_path,
        width=3.1 * inch,
        height=3.1 * inch
    )


    image_table = Table(
        [
            [
                original_image,
                heatmap_image
            ],

            [
                Paragraph(
                    "<b>Original CT Scan</b>",
                    normal_style
                ),

                Paragraph(
                    "<b>Grad-CAM Visualization</b>",
                    normal_style
                )
            ]
        ],
        colWidths=[
            3.2 * inch,
            3.2 * inch
        ]
    )


    image_table.setStyle(
        TableStyle([

            (
                "ALIGN",
                (0, 0),
                (-1, -1),
                "CENTER"
            ),

            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                8
            )

        ])
    )


    story.append(
        image_table
    )


    story.append(
        Spacer(
            1,
            20
        )
    )


    # ========================================================
    # MODEL PERFORMANCE
    # ========================================================

    story.append(
        Paragraph(
            "Model Performance",
            heading_style
        )
    )


    performance_data = [

        [
            "Metric",
            "Result"
        ],

        [
            "Accuracy",
            MODEL_METRICS["accuracy"]
        ],

        [
            "Precision",
            MODEL_METRICS["precision"]
        ],

        [
            "Recall / Sensitivity",
            MODEL_METRICS["recall"]
        ],

        [
            "Specificity",
            MODEL_METRICS["specificity"]
        ],

        [
            "F1 Score",
            MODEL_METRICS["f1"]
        ],

        [
            "Images Evaluated",
            MODEL_METRICS["images"]
        ]

    ]


    performance_table = Table(
        performance_data,
        colWidths=[
            3.5 * inch,
            2 * inch
        ]
    )


    performance_table.setStyle(
        TableStyle([

            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.lightgrey
            ),

            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),

            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),

            (
                "ALIGN",
                (1, 1),
                (1, -1),
                "CENTER"
            ),

            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                7
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                7
            )

        ])
    )


    story.append(
        performance_table
    )


    story.append(
        Spacer(
            1,
            20
        )
    )


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    story.append(
        Paragraph(
            "Confusion Matrix",
            heading_style
        )
    )


    matrix_data = [

        [
            "Actual / Predicted",
            "Abnormal",
            "Normal"
        ],

        [
            "Abnormal",
            "11",
            "0"
        ],

        [
            "Normal",
            "2",
            "9"
        ]

    ]


    matrix_table = Table(
        matrix_data,
        colWidths=[
            2.3 * inch,
            1.5 * inch,
            1.5 * inch
        ]
    )


    matrix_table.setStyle(
        TableStyle([

            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.lightgrey
            ),

            (
                "BACKGROUND",
                (0, 1),
                (0, -1),
                colors.lightgrey
            ),

            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),

            (
                "FONTNAME",
                (0, 0),
                (0, -1),
                "Helvetica-Bold"
            ),

            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),

            (
                "ALIGN",
                (1, 1),
                (-1, -1),
                "CENTER"
            ),

            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                8
            ),

            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                8
            )

        ])
    )


    story.append(
        matrix_table
    )


    story.append(
        Spacer(
            1,
            25
        )
    )


    # ========================================================
    # DISCLAIMER
    # ========================================================

    story.append(
        Paragraph(
            "<b>Important Note</b>",
            heading_style
        )
    )


    story.append(
        Paragraph(
            "This system is an academic AI-assisted "
            "analysis tool. The model performs "
            "abnormal versus normal image "
            "classification. The prediction is not "
            "a medical diagnosis and should not "
            "replace professional medical evaluation.",
            normal_style
        )
    )


    story.append(
        Spacer(
            1,
            10
        )
    )


    story.append(
        Paragraph(
            "CBAM + ResNet Deep Learning",
            normal_style
        )
    )


    # ========================================================
    # BUILD PDF
    # ========================================================

    document.build(
        story
    )




# ============================================================
# BATCH PDF REPORT — ONE PAGE PER IMAGE
# ============================================================

def create_batch_pdf_report(items, report_path):
    """Generate one combined PDF with one page per analyzed image."""

    document = SimpleDocTemplate(
        report_path,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=32,
        bottomMargin=32
    )

    styles = getSampleStyleSheet()
    story = []

    for index, item in enumerate(items):

        # Start every image on a new page.
        if index > 0:
            story.append(PageBreak())

        story.append(
            Paragraph("LungScan AI", styles["Title"])
        )

        story.append(
            Paragraph(
                "AI-Assisted CT Scan Analysis Report",
                styles["Heading2"]
            )
        )

        story.append(Spacer(1, 8))

        # Escape filenames before inserting them into ReportLab markup.
        from xml.sax.saxutils import escape

        safe_filename = escape(str(item["filename"]))

        story.append(
            Paragraph(
                f"<b>Image:</b> {safe_filename}",
                styles["BodyText"]
            )
        )

        story.append(Spacer(1, 10))

        result_data = [
            ["Prediction", item["prediction"]],
            ["Confidence", f'{item["confidence"]:.2f}%'],
            [
                "Abnormal Probability",
                f'{item["abnormal_probability"]:.2f}%'
            ],
            [
                "Normal Probability",
                f'{item["normal_probability"]:.2f}%'
            ]
        ]

        result_table = Table(
            result_data,
            colWidths=[2.35 * inch, 2.35 * inch]
        )

        result_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ])
        )

        story.append(result_table)
        story.append(Spacer(1, 12))

        story.append(
            Paragraph(
                "Original CT Scan and Grad-CAM Visualization",
                styles["Heading3"]
            )
        )

        original_image = ReportImage(
            item["original_path"],
            width=2.25 * inch,
            height=2.25 * inch,
            kind="proportional"
        )

        heatmap_image = ReportImage(
            item["heatmap_path"],
            width=2.25 * inch,
            height=2.25 * inch,
            kind="proportional"
        )

        image_table = Table(
            [
                [original_image, heatmap_image],
                [
                    Paragraph("Original CT Scan", styles["BodyText"]),
                    Paragraph("Grad-CAM Overlay", styles["BodyText"])
                ]
            ],
            colWidths=[2.55 * inch, 2.55 * inch]
        )

        image_table.setStyle(
            TableStyle([
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ])
        )

        story.append(image_table)
        story.append(Spacer(1, 12))

        story.append(
            Paragraph(
                "For educational and research use only. "
                "This AI prediction is not a medical diagnosis. "
                "Consult a qualified healthcare professional.",
                styles["Italic"]
            )
        )

    document.build(story)


# ============================================================
# BATCH PREDICTION — 1 TO 5 IMAGES
# ============================================================

@app.post("/predict-batch")
async def predict_batch(
    request: Request,
    files: List[UploadFile] = File(...)
):
    if not files or len(files) > 5:
        raise HTTPException(
            status_code=400,
            detail="Please upload between 1 and 5 images."
        )

    batch_id = uuid.uuid4().hex
    processed = []

    try:
        for uploaded in files:

            if (
                not uploaded.content_type
                or not uploaded.content_type.startswith("image/")
            ):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid image: {uploaded.filename}"
                )

            raw_data = await uploaded.read()

            if not raw_data:
                raise HTTPException(
                    status_code=400,
                    detail=f"Empty image: {uploaded.filename}"
                )

            try:
                original_image = Image.open(
                    io.BytesIO(raw_data)
                ).convert("RGB")
            except Exception:
                raise HTTPException(
                    status_code=400,
                    detail=f"Could not read image: {uploaded.filename}"
                )

            scan_id = uuid.uuid4().hex

            # Save original image.
            original_filename = f"original_{scan_id}.jpg"
            original_path = os.path.join(
                RESULTS_FOLDER,
                original_filename
            )

            original_image.save(original_path, format="JPEG")

            # Preprocess image.
            image_tensor = transform(
                original_image
            ).unsqueeze(0).to(device)

            image_tensor.requires_grad_(True)

            # Generate Grad-CAM.
            cam, prediction = generate_gradcam(image_tensor)

            # Get probabilities.
            with torch.no_grad():
                output = model(image_tensor.detach())
                probabilities = torch.softmax(output, dim=1)

            confidence = float(
                probabilities[0][prediction].item() * 100
            )

            abnormal_probability = float(
                probabilities[0][0].item() * 100
            )

            normal_probability = float(
                probabilities[0][1].item() * 100
            )

            # Create Grad-CAM overlay.
            resized_image = original_image.resize((224, 224))
            original_array = np.array(resized_image)

            heatmap = np.uint8(255 * cam)
            heatmap = cv2.applyColorMap(
                heatmap,
                cv2.COLORMAP_JET
            )
            heatmap = cv2.cvtColor(
                heatmap,
                cv2.COLOR_BGR2RGB
            )

            overlay = cv2.addWeighted(
                original_array,
                0.6,
                heatmap,
                0.4,
                0
            )

            heatmap_filename = f"heatmap_{scan_id}.jpg"
            heatmap_path = os.path.join(
                RESULTS_FOLDER,
                heatmap_filename
            )

            Image.fromarray(overlay).save(heatmap_path)

            # Store information for this image.
            processed.append({
                "id": scan_id,
                "filename": uploaded.filename or "scan.jpg",
                "prediction": labels[prediction],
                "confidence": round(confidence, 2),
                "abnormal_probability": round(
                    abnormal_probability, 2
                ),
                "normal_probability": round(
                    normal_probability, 2
                ),
                "original_path": original_path,
                "heatmap_path": heatmap_path,
                "original_url": (
                    f"{request.base_url}results/{original_filename}"
                ),
                "image_url": (
                    f"{request.base_url}results/{original_filename}"
                ),
                "heatmap_url": (
                    f"{request.base_url}results/{heatmap_filename}"
                ),
                "timestamp": datetime.now().strftime(
                    "%d %b %Y, %I:%M %p"
                )
            })

        # Generate ONE combined PDF after all images are processed.
        report_filename = f"lung_scan_batch_report_{batch_id}.pdf"
        report_path = os.path.join(
            RESULTS_FOLDER,
            report_filename
        )

        create_batch_pdf_report(processed, report_path)

        report_url = (
            f"{request.base_url}results/{report_filename}"
        )

        # Update history only after the entire batch is ready.
        history = load_history()

        for item in processed:
            history_item = {
                key: item[key]
                for key in (
                    "id",
                    "filename",
                    "prediction",
                    "confidence",
                    "abnormal_probability",
                    "normal_probability",
                    "original_url",
                    "image_url",
                    "heatmap_url",
                    "timestamp"
                )
            }

            history_item["report_url"] = report_url
            history.insert(0, history_item)

        save_history(history)

        # Return the results for every image.
        public_results = []

        for item in processed:
            public_results.append({
                "id": item["id"],
                "filename": item["filename"],
                "prediction": item["prediction"],
                "confidence": item["confidence"],
                "probabilities": {
                    "abnormal": item["abnormal_probability"],
                    "normal": item["normal_probability"]
                },
                "original_url": item["original_url"],
                "heatmap_url": item["heatmap_url"],
                "report_url": report_url
            })

        return {
            "count": len(public_results),
            "results": public_results,
            "report_url": report_url,
            "message": (
                f"Successfully analyzed {len(public_results)} image(s)."
            )
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Batch analysis failed: {str(exc)}"
        )


# ============================================================
# PREDICTION + GRAD-CAM + PDF
# ============================================================

@app.post(
    "/predict-with-heatmap",
    response_model=AnalysisResponse
)
async def predict_with_heatmap(

    request: Request,

    file: UploadFile = File(...)
):

    # --------------------------------------------------------
    # Validate file
    # --------------------------------------------------------

    if (
        not file.content_type
        or not file.content_type.startswith("image/")
    ):

        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file."
        )


    try:

        # ====================================================
        # READ IMAGE
        # ====================================================

        image_data = await file.read()

        original_image = Image.open(
            io.BytesIO(image_data)
        ).convert("RGB")


        # ====================================================
        # UNIQUE ID
        # ====================================================

        unique_id = uuid.uuid4().hex


        # ====================================================
        # SAVE ORIGINAL IMAGE
        # ====================================================

        original_filename = (
            f"original_{unique_id}.jpg"
        )

        original_path = os.path.join(
            RESULTS_FOLDER,
            original_filename
        )


        original_image.save(
            original_path,
            format="JPEG"
        )


        # ====================================================
        # PREPROCESS
        # ====================================================

        image_tensor = transform(
            original_image
        )

        image_tensor = image_tensor.unsqueeze(0)

        image_tensor = image_tensor.to(device)

        image_tensor.requires_grad_(True)


        # ====================================================
        # GRAD-CAM
        # ====================================================

        cam, prediction = generate_gradcam(
            image_tensor
        )


        # ====================================================
        # PREDICTION PROBABILITIES
        # ====================================================

        with torch.no_grad():

            output = model(
                image_tensor.detach()
            )

            probabilities = torch.softmax(
                output,
                dim=1
            )


        confidence = (
            probabilities[0][prediction].item()
            * 100
        )


        abnormal_probability = (
            probabilities[0][0].item()
            * 100
        )


        normal_probability = (
            probabilities[0][1].item()
            * 100
        )


        # ====================================================
        # RESIZE ORIGINAL
        # ====================================================

        resized_image = original_image.resize(
            (224, 224)
        )


        original_array = np.array(
            resized_image
        )


        # ====================================================
        # CREATE HEATMAP
        # ====================================================

        heatmap = np.uint8(
            255 * cam
        )


        heatmap = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )


        heatmap = cv2.cvtColor(
            heatmap,
            cv2.COLOR_BGR2RGB
        )


        # ====================================================
        # CREATE OVERLAY
        # ====================================================

        overlay = cv2.addWeighted(
            original_array,
            0.6,
            heatmap,
            0.4,
            0
        )


        # ====================================================
        # SAVE HEATMAP
        # ====================================================

        heatmap_filename = (
            f"heatmap_{unique_id}.jpg"
        )


        heatmap_path = os.path.join(
            RESULTS_FOLDER,
            heatmap_filename
        )


        Image.fromarray(
            overlay
        ).save(
            heatmap_path
        )


        # ====================================================
        # CREATE PDF
        # ====================================================

        report_filename = (
            f"lung_scan_report_{unique_id}.pdf"
        )


        report_path = os.path.join(
            RESULTS_FOLDER,
            report_filename
        )


        create_pdf_report(

            filename=file.filename,

            prediction=labels[
                prediction
            ],

            confidence=confidence,

            abnormal_probability=(
                abnormal_probability
            ),

            normal_probability=(
                normal_probability
            ),

            original_path=original_path,

            heatmap_path=heatmap_path,

            report_path=report_path
        )


        # ====================================================
        # URLS
        # ====================================================

        heatmap_url = (
            f"{request.base_url}"
            f"results/{heatmap_filename}"
        )


        report_url = (
            f"{request.base_url}"
            f"results/{report_filename}"
        )

        # ====================================================
        # SAVE ANALYSIS TO HISTORY
        # ====================================================

        history = load_history()

        history_item = {

            "id": unique_id,

            "filename": file.filename,

            "prediction": labels[
                prediction
            ],

            "confidence": round(
                confidence,
                2
            ),

            "abnormal_probability": round(
                abnormal_probability,
                2
            ),

            "normal_probability": round(
                normal_probability,
                2
            ),

            "original_url": (
                f"{request.base_url}results/{original_filename}"
            ),

            "image_url": (
                f"{request.base_url}results/{original_filename}"
            ),

            "heatmap_url": heatmap_url,

            "report_url": report_url,

            "timestamp": datetime.now().strftime(
                "%d %b %Y, %I:%M %p"
            )

        }

        history.insert(
            0,
            history_item
        )

        save_history(
            history
        )


        # ====================================================
        # RESPONSE
        # ====================================================

        return {

            "filename": file.filename,

            "prediction": labels[
                prediction
            ],

            "confidence": round(
                confidence,
                2
            ),

            "probabilities": {

                "abnormal": round(
                    abnormal_probability,
                    2
                ),

                "normal": round(
                    normal_probability,
                    2
                )

            },

            "heatmap_url": heatmap_url,

            "report_url": report_url,

            "message": (
                "Prediction, Grad-CAM and "
                "PDF report generated successfully"
            )

        }


    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {str(e)}"
        )




