# Face Swapper

A modern, high-quality face swapping application built with **Streamlit**, **InsightFace**, and **GFPGAN**.



## ✨ Features

- **Automatic Face Swapping**: Instantly swaps faces when both Source and Target images are uploaded.
- **High-Quality Enhancement**: Uses GFPGAN to restore and enhance the quality of the swapped face.
- **Modern UI**: Dark/Neon aesthetic with a clean sidebar layout.
- **Privacy Focused**: Runs entirely locally on your machine.
- **Downloadable Results**: Save your creations with a single click.

## 🛠️ Installation

### Prerequisites
- Python 3.10+ (Tested on Python 3.12)
- CUDA-compatible GPU (Recommended for faster processing)

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/abhinavgautam08/Face-Swapper.git
   cd Face-Swapper
   ```

2. **Install Dependencies**
   
   *Note: On Windows, you may need a pre-built wheel for `insightface` if you encounter C++ build errors.*
   
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the App**
   ```bash
   streamlit run app.py
   ```

## 🚀 Usage

1. Open the app in your browser (usually `http://localhost:8501`).
2. Use the **Sidebar** to upload images:
   - **Target Image**: The image containing the face you want to replace.
   - **Source Image**: The image containing the face you want to use as the replacement.
3. The app will automatically process the images.
4. Once complete, click **Download** to save the result.

## 📦 Tech Stack

- [Streamlit](https://streamlit.io/) - UI Framework
- [InsightFace](https://github.com/deepinsight/insightface) - Face Analysis & Swapping
- [GFPGAN](https://github.com/TencentARC/GFPGAN) - Face Restoration
- [ONNX Runtime](https://onnxruntime.ai/) - Inference Engine

# Face-Swapper
