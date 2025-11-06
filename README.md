# PCOD Detection System 🔬

A deep learning-based application that detects Polycystic Ovary Disease (PCOD) from ultrasound images using a Convolutional Neural Network (CNN) model.

## 🎯 Features

- Interactive web interface built with Streamlit
- Real-time PCOD detection from ultrasound images
- Support for multiple image formats (JPG, JPEG, PNG)
- Fast and accurate classification
- User-friendly interface with image preview
- Professional medical imaging processing
- Automatic image preprocessing and normalization

## 📊 Model Performance

The CNN model is trained to classify ultrasound images into two categories:
- PCOD Infected
- Not Infected (Normal)

The model is trained on a comprehensive dataset:
- Training Set Size: 1,924 images
  - Infected: 781 images
  - Not Infected: 1,143 images

## 🛠️ Technologies Used

- **Python 3.x**
- **TensorFlow 2.20.0** - Deep Learning Framework
- **OpenCV 4.12.0** - Image Processing
- **Streamlit 1.51.0** - Web Interface
- **Pillow 12.0.0** - Image Handling
- **NumPy 2.2.6** - Numerical Operations
- **Keras 3.12.0** - Neural Network API

## 📁 Project Structure

```
PCOD_Detection_system/
│
├── app.py                 # Main Streamlit application
├── train.py              # Model training script
├── evaluate_model.py     # Model evaluation script
├── requirements.txt      # Project dependencies
│
├── dataset/             # Dataset directory
│   ├── train/          # Training data (1,924 images)
│   │   ├── infected/   # 781 images
│   │   └── notinfected/ # 1,143 images
│   └── test/           # Testing data
│       ├── infected/
│       └── notinfected/
│
└── models/             # Trained model directory
    └── pcos_cnn_model.h5  # Trained CNN model
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Git (optional)
- Windows OS (tested on Windows PowerShell)

### Installation

1. Clone the repository or download the project:
```bash
git clone https://github.com/ShivamBhoyar/PCOD_Detection_system.git
cd PCOD_Detection_system
```

2. Create and activate a virtual environment (recommended):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install the required dependencies:
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Running the Application

1. Navigate to the project directory
2. Run the Streamlit application:
```powershell
streamlit run app.py
```
3. Open your web browser and go to the URL shown in the terminal (typically http://localhost:8501)

## 🎓 Model Training

The CNN model is trained on a comprehensive dataset of 1,924 ultrasound images:
- 781 PCOD Infected ultrasound images
- 1,143 Non-infected (normal) ultrasound images

The model architecture uses a CNN optimized for medical image classification with the following preprocessing steps:
- Images are resized to 128x128 pixels
- Pixel values are normalized to [0,1] range
- RGB channel preservation for consistent analysis

## 💡 Usage Tips

1. **Image Quality**: Upload clear ultrasound images for better accuracy
2. **Supported Formats**: Use .jpg, .jpeg, or .png image formats
3. **Image Size**: The system automatically resizes images to 128x128 pixels
4. **Interpretation**: Results show either "PCOD Detected" or "No PCOD Detected"
5. **Professional Use**: This tool is designed to assist medical professionals and should not be used as the sole diagnostic tool

## Troubleshooting

- If the model fails to load, verify that `models/pcos_cnn_model.h5` exists
- For slow performance, consider using a machine with GPU support
- Ensure all dependencies are correctly installed from requirements.txt
- Check image format compatibility if upload fails

🤝 Contributing

Contributions are welcome! Please feel free to contact the repository owneror the collaborator if you wish to contribute or collabroate.

📝 License

© 2025 Shivam Bhoyar — All rights reserved.
This project is licensed under a proprietary license.
You may not copy, reproduce, distribute, or use this code or its components without prior written permission.
For licensing inquiries, contact: shivambhoyarofficial@gmail.com, sanz.wadibhasme8@gmail.com

📧 Contact

For any queries or suggestions, please feel free to reach out to shivambhoyarofficial@gmail.com, sanz.wadibhasme8@gmail.com