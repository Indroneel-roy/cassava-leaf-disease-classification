# 🌿 Cassava Disease Detection System

An AI-powered disease detection system for cassava leaves using Vision Transformer (ViT) with FastAPI backend and Streamlit frontend.

## 🎯 Features

- **High Accuracy**: 87.15% validation accuracy using Vision Transformer
- **5 Disease Classes**: CBB, CBSD, CGM, CMD, and Healthy
- **Real-time Predictions**: Fast inference with GPU support
- **Batch Processing**: Upload and analyze multiple images
- **RESTful API**: FastAPI backend with automatic documentation
- **Modern UI**: Interactive Streamlit frontend

## 🏗️ Architecture

```
┌─────────────┐      HTTP      ┌─────────────┐      PyTorch     ┌─────────────┐
│  Streamlit  │ ──────────────> │   FastAPI   │ ──────────────> │  ViT Model  │
│  Frontend   │ <────────────── │   Backend   │ <────────────── │  (87.15%)   │
└─────────────┘   JSON/Image    └─────────────┘    Predictions   └─────────────┘
```

## 📁 Project Structure

```
cassava-disease-detection/
├── notebooks/          # Training notebooks
├── backend/           # FastAPI application
├── frontend/          # Streamlit application
```

## 🎓 Model Information

- **Architecture**: Vision Transformer (ViT-Base)
- **Input Size**: 224x224 RGB images
- **Training Dataset**: Kaggle Cassava Leaf Disease
- **Validation Accuracy**: 87.15%
- **Framework**: PyTorch + timm library

### Disease Classes

| ID | Disease | Severity | Symptoms |
|----|---------|----------|----------|
| 0 | Cassava Bacterial Blight (CBB) | High | Water-soaked lesions, wilting |
| 1 | Cassava Brown Streak Disease (CBSD) | High | Brown streaks on stems |
| 2 | Cassava Green Mottle (CGM) | Medium | Green mottling, distorted leaves |
| 3 | Cassava Mosaic Disease (CMD) | High | Mosaic patterns, leaf distortion |
| 4 | Healthy | None | No disease symptoms |

## 🔧 API Usage

### Single Image Prediction

```python
import requests

url = "http://localhost:8000/predict"
files = {"file": open("leaf_image.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

### Batch Prediction

```python
files = [
    ("files", open("image1.jpg", "rb")),
    ("files", open("image2.jpg", "rb"))
]
response = requests.post("http://localhost:8000/predict-batch", files=files)
print(response.json())
```

## 📊 Performance Metrics

```
                    Precision  Recall  F1-Score
CBB                   0.823    0.756    0.788
CBSD                  0.891    0.823    0.856
CGM                   0.745    0.812    0.777
CMD                   0.934    0.956    0.945
Healthy               0.867    0.891    0.879

Overall Accuracy: 87.15%
```

## 📄 License

## 🙏 Acknowledgments

- Kaggle Cassava Leaf Disease Classification Competition
- PyTorch and timm library developers
- FastAPI and Streamlit teams



**⭐ If you find this project helpful, please give it a star!**
