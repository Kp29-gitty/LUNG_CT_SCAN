LungScan AI – Lung Cancer Detection Using CT Scan Images

A. Project Overview

Lung cancer detection at an early stage is important for improving patient outcomes. However, manually analysing CT scan images can be time-consuming and requires medical expertise.

LungScan AI aims to provide a research-oriented solution by combining deep learning and explainable AI techniques to assist in pulmonary CT image analysis.

The application allows users to upload CT scan images, view classification results with confidence scores, analyse multiple images, and download a compiled report.

B. Key Features

- AI-Based Image Classification: Classifies lung CT scan images as Normal or Abnormal.
- ResNet18 with CBAM: Uses a deep learning architecture integrated with an attention mechanism for feature extraction.
- Image Upload: Supports uploading individual CT scan images.
- Batch Processing: Allows users to upload and analyse up to five CT scan images simultaneously.
- Confidence Scores: Displays prediction confidence for each analysed image.
- Grad-CAM Visualization: Generates heatmaps to highlight image regions contributing to model predictions.
- Analysis Dashboard: Displays scan statistics and prediction summaries.
- Analysis History: Provides access to previous scan analysis results.
- PDF Report Generation: Allows users to download compiled analysis reports.

C. Technologies Used
Frontend| React.js, Vite
Backend| Python, FastAPI
Deep Learning| PyTorch
Model Architecture| ResNet18, CBAM
Explainable AI| Grad-CAM
Dataset| LIDC-IDRI
Image Processing| Image preprocessing and normalization

D. System Architecture

The application follows a client-server architecture.

1. User Interface: Users upload CT scan images through the React and Vite frontend.
2. Backend Processing: FastAPI receives the uploaded images and handles validation and preprocessing.
3. Image Preprocessing: Images are resized to 224 × 224 pixels, normalized, and converted into tensors.
4. Deep Learning Model: The ResNet18-CBAM model processes the images and generates predictions.
5. Classification: The system classifies each image as Normal or Abnormal and displays its confidence score.
6. Explainability: Grad-CAM generates heatmaps to visualize the regions contributing to the prediction.
7. Result Generation: The application displays the results and provides downloadable reports.

E. Dataset

The project uses the publicly available LIDC-IDRI (Lung Image Database Consortium and Image Database Resource Initiative) dataset.

The dataset contains thoracic CT scans and annotations provided by experienced radiologists. It serves as the data source for developing and evaluating pulmonary CT image classification models.

Dataset Reference: https://www.cancerimagingarchive.net/collection/lidc-idri/

Model Description

ResNet18

ResNet18 is a Convolutional Neural Network (CNN) architecture that uses residual connections to improve the training of deep neural networks. It extracts relevant visual features such as shapes, edges, and textures from CT images.

CBAM (Convolutional Block Attention Module)

CBAM is an attention mechanism that improves feature representation through:

- Channel Attention: Focuses on important feature channels.
- Spatial Attention: Highlights potentially relevant spatial regions within feature maps.

The integration of CBAM with ResNet18 helps the model focus on informative image features during classification.

Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to generate heatmaps that highlight image regions contributing to the model's predictions.

These heatmaps provide visual insights into the model's decision-making process.

- Integration of advanced deep learning architectures.
- Support for complete 3D CT scan volume analysis.
- Classification of different types of lung abnormalities.
- Improved explainable AI visualization techniques.
- Secure patient history management.
- Cloud-based deployment for better accessibility and scalability.
- Further evaluation using larger and more diverse datasets.




