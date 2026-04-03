# Jellyfish Species Classification 🌊🪼

A Deep Learning project to classify 6 different species of jellyfish using Transfer Learning and Fine-tuning. This project demonstrates the transition from a baseline CNN to a high-performance model using **MobileNetV2**.

## 🚀 Project Overview
The goal of this project is to accurately identify jellyfish types from images. Recognizing marine species is crucial for ecological monitoring and safety. We achieved a **91% Validation Accuracy** and **85% Test Accuracy** through iterative model optimization.

## 📊 Dataset
The dataset consists of approximately 1000 images categorized into 6 classes:
- Moon Jellyfish
- Barrel Jellyfish
- Blue Jellyfish
- Compass Jellyfish
- Lion’s Mane Jellyfish
- Mauve Stinger Jellyfish

**Pre-processing:** Images were resized to `128x128`, normalized, and augmented to prevent overfitting.

## 🏗️ Model Evolution

### Phase 1: Custom CNN (Baseline)
- Built a 3-layer Convolutional Neural Network from scratch.
- **Results:** ~68% Test Accuracy.
- **Observation:** High overfitting due to the small dataset size.

### Phase 2: Transfer Learning (MobileNetV2)
- Leveraged the pre-trained **MobileNetV2** architecture (trained on ImageNet).
- Froze the base layers and added a custom classification head (GlobalAveragePooling, Dense 256, Dropout 0.4).
- **Results:** Jumped to ~85% Validation Accuracy.

### Phase 3: Fine-Tuning
- Unfroze the top 20 layers of MobileNetV2.
- Re-trained with a very low learning rate ($1 \times 10^{-5}$).
- **Final Results:** **91% Validation Accuracy** and **85% Test Accuracy**.

## 📈 Evaluation
The model performs exceptionally well on distinct species like *Compass* and *Lion’s Mane* (1.00 Recall). 

| Metric | Score |
| --- | --- |
| **Validation Accuracy** | 91% |
| **Test Accuracy** | 85% |
| **Macro Avg F1-Score** | 0.84 |

## 🛠️ Tech Stack
- **Framework:** TensorFlow / Keras
- **Libraries:** NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn
- **Architecture:** MobileNetV2

## 💻 How to Use
1. Clone the repository.
2. Load the trained model:
   ```python
   from tensorflow.keras.models import load_model
   model = load_model('models/jellyfish_finetuned_v2.h5')
