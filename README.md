# Cat vs Dog Image Classifier

A simple **binary image classification** project (cats vs dogs) built using **Transfer Learning with MobileNetV2** and **TensorFlow / Keras**.

Two models are trained and compared to observe the impact of **data augmentation** and **fine-tuning strategies**.

---

## Project Overview

- **ModelV1**
  - Basic training
  - No data augmentation
  - No validation split

- **ModelV2**
  - Data augmentation
  - Validation split (20%)
  - Improved fine-tuning

Both models use **MobileNetV2 (ImageNet weights)** as a feature extractor with a custom classification head.

---

## Model Architecture

- MobileNetV2 (without top layers)
- Global Average Pooling
- Dense (128, ReLU)
- Dropout (0.5)
- Sigmoid output (binary classification)

---

## Training & Testing Process

- The models are trained on a dataset containing:
  - **500 cat images**
  - **500 dog images**

- Images are resized to **160×160** and normalized before training.

- **ModelV1** is trained on the full dataset without augmentation.
- **ModelV2** uses data augmentation and a **20% validation split** to improve generalization.

- For evaluation:
  - The test set contains **100 cat images** and **100 dog images**
  - The testing script randomly selects:
    - **5 cats**
    - **5 dogs**
  - Each selected image is evaluated by **both models**, and predictions are compared.

---

## Project Structure
(Note: You will need to provide your own dataset for training and testing)
```text
.
├── train/
│   ├── cats/
│   └── dogs/
├── test/
│   ├── cats/
│   └── dogs/
├── modelv1.py
├── modelv2.py
├── test.py
├── modelv1.keras
├── modelv2.keras
└── README.md
```

## Usage

Train ModelV1 (creates a .keras file):
```bash
python modelv1.py
```

Train ModelV2 (creates a .keras file):
```bash
python modelv1.py
```

Test and compare models (requires .keras files for both models):
```bash
python test.py
```