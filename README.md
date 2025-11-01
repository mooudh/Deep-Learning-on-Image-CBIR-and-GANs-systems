# Content-Based Image Retrieval & GAN

A comprehensive deep learning project implementing **Content-Based Image Retrieval (CBIR)** and **Generative Adversarial Networks (GANs)** for flower image analysis. This project compares different pre-trained CNN models for image similarity search and implements a DCGAN for generating synthetic flower images.

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Features](#features)
- [Requirements](#requirements)
- [Dataset](#dataset)
- [Part 1: Content-Based Image Retrieval](#part-1-content-based-image-retrieval-cbir)
- [Part 2: Generative Adversarial Network](#part-2-generative-adversarial-network-gan)
- [Results](#results)
- [Usage](#usage)
- [Performance Metrics](#performance-metrics)
- [Technical Details](#technical-details)

## 🎯 Overview

This project consists of two main components:

1. **Content-Based Image Retrieval System**: Implements and compares three state-of-the-art deep learning models (ResNet50, VGG16, and InceptionV3) for finding visually similar images from a flower dataset based on a query image.

2. **Generative Adversarial Network**: Implements a Deep Convolutional GAN (DCGAN) to generate synthetic flower images from random noise vectors.

## 📁 Project Structure

```
flowers/
├── Content-Based Image Retrieval & GAN.ipynb  # Main Jupyter notebook
├── flowers/                                    # Dataset directory (Part 1)
├── flowers2/                                   # Dataset directory (Part 2 - GAN)
├── tulips.jpg                                  # Query image for CBIR
├── resnet50_model.keras                       # Saved ResNet50 model
├── vgg16_model.keras                          # Saved VGG16 model
├── inception_model.keras                      # Saved InceptionV3 model
├── requirements.txt                           # Python dependencies
└── README.md                                  # This file
```

## ✨ Features

### Part 1: CBIR System
- Feature extraction using pre-trained models (ResNet50, VGG16, InceptionV3)
- Cosine similarity-based image matching
- Precision, Recall, and F1-score evaluation
- Visual comparison of retrieved images
- Performance comparison across models

### Part 2: GAN Implementation
- DCGAN architecture with Generator and Discriminator
- Training on flower images (64x64 resolution)
- Synthetic image generation from random noise
- Custom training loop with loss tracking

## 📦 Requirements

### Python Libraries

```python
tensorflow >= 2.x
keras
numpy
opencv-python (cv2)
matplotlib
PIL (Pillow)
scikit-learn
pandas
```

Install dependencies:

```bash
# Option 1: Install using requirements.txt (recommended)
pip install -r requirements.txt

# Option 2: Install packages individually
pip install tensorflow opencv-python numpy matplotlib pillow scikit-learn pandas ipython jupyter
```

### System Requirements
- Python 3.7+
- GPU recommended (for faster training)
- Sufficient RAM for loading image datasets

## 🗂️ Dataset

### Part 1: CBIR Dataset
- **Path**: `flowers/`
- **Structure**: Images organized in subdirectories by class
- **Image Size**: 224×224 pixels
- **Preprocessing**: Normalized to [0, 1] range
- **Format**: Each subdirectory represents a flower class

### Part 2: GAN Dataset
- **Path**: `flowers2/`
- **Image Size**: 64×64 pixels
- **Total Images**: 3000
- **Preprocessing**: Normalized to [-1, 1] range (required for GAN training)

## 🔍 Part 1: Content-Based Image Retrieval (CBIR)

### Overview
The CBIR system extracts deep features from images using pre-trained CNN models and finds similar images using cosine similarity.

### Models Evaluated

1. **ResNet50**
   - Pre-trained on ImageNet
   - Feature extraction using average pooling
   - Execution time: ~275 seconds

2. **VGG16**
   - Pre-trained on ImageNet
   - Feature extraction using average pooling
   - Execution time: ~809 seconds

3. **InceptionV3**
   - Pre-trained on ImageNet
   - Feature extraction using average pooling
   - Execution time: ~168 seconds ⚡ (Fastest)

### Workflow

1. **Data Loading**: Load and preprocess images from `flowers/` directory
2. **Feature Extraction**: Extract deep features using pre-trained models
3. **Query Processing**: Process query image and extract its features
4. **Similarity Calculation**: Compute cosine similarity between query and dataset features
5. **Retrieval**: Retrieve top-N most similar images
6. **Evaluation**: Calculate Precision, Recall, and F1-score

### Key Features

- **Feature Extraction**: Uses transfer learning to extract 2048-dimensional feature vectors
- **Similarity Metric**: Cosine similarity for comparing feature vectors
- **Visualization**: Displays query image with top 20 similar matches in a grid layout
- **Performance Analysis**: Precision vs. number of retrieved images visualization

## 🎨 Part 2: Generative Adversarial Network (GAN)

### Overview
A Deep Convolutional GAN (DCGAN) implementation for generating synthetic flower images.

### Architecture

#### Generator Network
- **Input**: Random noise vector (latent dimension: 100)
- **Architecture**:
  - Dense layer: 4×4×256 units
  - Multiple Conv2DTranspose layers for upsampling
  - Batch Normalization after each layer
  - ReLU activation (except output layer)
  - Output: 64×64×3 images with tanh activation

#### Discriminator Network
- **Input**: 64×64×3 images
- **Architecture**:
  - Multiple Conv2D layers for downsampling
  - Batch Normalization and Dropout (0.2)
  - LeakyReLU activation (negative slope: 0.2)
  - Output: Binary classification (real/fake) with sigmoid activation

### Training Process

1. **Discriminator Training**:
   - Trained on mixed batch of real and generated images
   - Labels: 1 for real, 0 for fake
   - Label smoothing: Random noise added to labels (0.05)

2. **Generator Training**:
   - Generates images from random noise
   - Trained to fool discriminator (target label: 0 but discriminator should predict as real)
   - Uses Binary Crossentropy loss

### Training Configuration

- **Epochs**: 500
- **Batch Size**: 32
- **Optimizer**: Adam (learning rate: 1e-4)
- **Loss Function**: Binary Crossentropy
- **Image Normalization**: [-1, 1] range

## 📊 Results

### CBIR Performance Comparison

| Model | Execution Time (s) | Precision | Recall | F1 Score |
|-------|-------------------|-----------|--------|----------|
| **ResNet50** | 275.27 | 0.20 | 0.01 | 0.01 |
| **VGG16** | 809.02 | 0.65 | 0.02 | 0.04 |
| **InceptionV3** | 168.22 | **0.95** | 0.03 | **0.06** |

### Key Findings

- **InceptionV3** achieved the highest precision (0.95) and fastest execution time
- VGG16 showed moderate precision (0.65) but slower performance
- ResNet50 had lower precision but faster than VGG16
- Precision@K analysis shows InceptionV3 maintains high precision across different K values

### GAN Results

- Generator successfully creates synthetic flower images after training
- Discriminator and Generator losses tracked during training
- Generated images improve with more training epochs

## 🚀 Usage

### Running the CBIR System

1. **Prepare Dataset**:
   ```python
   # Ensure images are in 'flowers/' directory
   # Each class should be in a separate subdirectory
   ```

2. **Run Feature Extraction**:
   - Execute cells to load models and extract features
   - Features are saved for faster subsequent runs

3. **Query Image Retrieval**:
   ```python
   # Place query image as 'tulips.jpg' in the root directory
   # Or modify the path in the notebook
   ```

4. **Evaluate Results**:
   - Visualize retrieved images
   - Check precision, recall, and F1 scores

### Running the GAN

1. **Prepare Dataset**:
   ```python
   # Ensure images are in 'flowers2/' directory
   # Images will be automatically resized to 64×64
   ```

2. **Build Models**:
   - Generator and Discriminator models are defined in the notebook

3. **Train GAN**:
   ```python
   # Training runs for 500 epochs
   # Monitor d_loss and g_loss during training
   ```

4. **Generate Images**:
   ```python
   # After training, generate new images from random noise
   noise = tf.random.normal([32, 100])
   generated_images = G_model(noise, training=False)
   ```

## 📈 Performance Metrics

### CBIR Metrics Explained

- **Precision**: Fraction of retrieved images that are relevant
  - Formula: `relevant_retrieved / total_retrieved`

- **Recall**: Fraction of relevant images that are retrieved
  - Formula: `relevant_retrieved / total_relevant`

- **F1 Score**: Harmonic mean of precision and recall
  - Formula: `2 × (precision × recall) / (precision + recall)`

### Evaluation Method

- Query image is selected from the dataset
- Top 21 similar images are retrieved (excluding query itself)
- Metrics calculated based on class labels
- Precision@K curve shows precision at different K values

## 🔧 Technical Details

### Feature Extraction
- Uses pre-trained ImageNet weights
- Global Average Pooling for feature vector extraction
- Feature dimensions:
  - ResNet50: 2048 features
  - VGG16: 512 features
  - InceptionV3: 2048 features

### Image Preprocessing
- **CBIR**: Resize to 224×224, normalize to [0, 1]
- **GAN**: Resize to 64×64, normalize to [-1, 1]

### Similarity Computation
- **Method**: Cosine Similarity
- **Formula**: `cos(θ) = (A · B) / (||A|| × ||B||)`

### GAN Training Tricks
- Label smoothing (0.05 noise added to labels)
- Batch Normalization for stable training
- Dropout (0.2) in Discriminator
- LeakyReLU (negative slope: 0.2) in Discriminator
- ReLU in Generator

## 📝 Notes

- Models are saved in Keras format (`.keras`) for future use
- Feature vectors can be saved as pickle files for faster loading
- GAN training requires careful monitoring to avoid mode collapse
- More training epochs improve GAN image quality
- GPU acceleration significantly speeds up both CBIR and GAN training

## 🎓 Learning Outcomes

This project demonstrates:
- Transfer learning for feature extraction
- Image similarity search using deep learning
- Comparative analysis of CNN architectures
- DCGAN implementation from scratch
- Evaluation metrics for retrieval systems
- Practical application of adversarial training


