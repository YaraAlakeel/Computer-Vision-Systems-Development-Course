# 🌴 Saudi Date Fruit Variety Classification — Computer Vision Final Project

🔗 **SDAIA Academy GitHub:** [https://github.com/SDAIAAcademy](https://github.com/SDAIAAcademy)

Deep-learning image classifier that recognises **9 Saudi date varieties** from a single photo, built as the final project of the **SDAIA Academy Computer Vision Systems Development Course**.

**Best result:** fine-tuned **ResNet18** — **97.6 % test accuracy**, **0.977 Macro-F1**, **3.75 ms per photo**.

---

## 📌 Project Overview

This project takes a photo of a date fruit (تمر) and predicts which of nine Saudi varieties it is. It walks through the complete computer-vision pipeline covered in the course:

**Data exploration → Augmentation → Custom CNN → Pretrained models (Transfer Learning) → Class-imbalance handling → Fine-tuning → Evaluation (Accuracy / Precision / Recall / Macro-F1 / Confusion Matrix) → Speed & size comparison → Live webcam demo → ONNX deployment.**

Five models were trained and compared; the best one was saved (`best_model.pt`) and exported to ONNX for deployment outside PyTorch.

## ❓ Problem Description

Saudi Arabia produces many date varieties that differ only subtly in **colour, shape, size and skin texture**. Telling them apart by eye requires experience, yet sorting and labelling dates correctly matters for markets, packaging and quality control.

**Goal:** build a model that classifies a date photo into one of 9 varieties accurately, quickly, and small enough to run in a real application (e.g. a phone app or a sorting camera).

Challenges:
- Several varieties look very similar (light/medium brown, oval, wrinkled skin).
- A small dataset (1,658 images) — too little to train a deep network from scratch.
- Mild class imbalance (largest class has ~2× the images of the smallest).

## 🗂️ Dataset & Model Used

### Dataset
[**Date Fruit Image Dataset in Controlled Environment**](https://www.kaggle.com/datasets/wadhasnalhamdan/date-fruit-image-dataset-in-controlled-environment) (Kaggle)

- **1,658** high-resolution photos taken on a plain white background
- **9 varieties:** Ajwa, Galaxy, Medjool, Meneifi, Nabtat Ali, Rutab, Shaishe, Sokari, Sugaey

| Variety | Images | | Variety | Images |
|---|---|---|---|---|
| Ajwa | 175 | | Rutab | 146 |
| Galaxy | 190 | | Shaishe | 171 |
| Medjool | 135 | | Sokari | 264 |
| Meneifi | 232 | | Sugaey | 168 |
| Nabtat Ali | 177 | | **Total** | **1,658** |

Imbalance ratio (max / min) = **1.96**.

**Split (stratified, `random_state=42`):** Train 70 % (1,160) · Validation 15 % (249) · Test 15 % (249).

### Models
| # | Model | Strategy |
|---|---|---|
| 1 | **Custom CNN** | Built from scratch: 3 × (Conv → ReLU → MaxPool) → Global Avg Pool → Dropout → Linear |
| 2 | **ResNet18** | Pretrained on ImageNet, frozen feature extractor (only the last layer trained) |
| 3 | **MobileNetV3-Small** | Pretrained, frozen feature extractor |
| 4 | **EfficientNet-B0** | Pretrained, frozen feature extractor |
| 5 | **ResNet18 fine-tuned** ⭐ | Pretrained, `layer4` un-frozen, weighted loss, lr = 0.0001, 10 epochs |

## 🔄 Workflow / Architecture

```
 Photos (9 folders)
        │
        ▼
 Explore & split ──► Train 70% │ Val 15% │ Test 15%
        │
        ▼
 Pre-processing ── Resize 256 → Crop 224 → ToTensor → Normalize (ImageNet mean/std)
        │            + Augmentation (train only): RandomCrop, HorizontalFlip,
        │                                         Rotation ±15°, Brightness ±30%
        ▼
 Training ──┬── Custom CNN (from scratch)
            ├── ResNet18 / MobileNetV3 / EfficientNet-B0  (frozen, new last layer)
            └── ResNet18 fine-tuned (layer4 un-frozen + class-weighted loss)
        │        Loss: CrossEntropy · Optimizer: Adam · best epoch kept by val accuracy
        ▼
 Evaluation on Test set ── Accuracy, Precision, Recall, Macro-F1, Confusion Matrix
        │                   + inference time (ms/photo) + model size (MB)
        ▼
 Best model ──► best_model.pt ──► live webcam demo (OpenCV)
                             └──► date_classifier.onnx (ONNX Runtime)
```

**Class imbalance** is handled with class weights in the loss:
`weight = total_train_photos / (num_classes × photos_in_class)` — e.g. Medjool (fewest) gets 1.37, Sokari (most) gets 0.70.

## 📊 Results & Evaluation

Test set (249 photos never seen during training):

| Model | Accuracy | Precision | Recall | Macro-F1 | Time / photo* | Size |
|---|---|---|---|---|---|---|
| ⭐ **ResNet18 fine-tuned** | **0.976** | **0.979** | **0.976** | **0.977** | 3.75 ms | 42.65 MB |
| EfficientNet-B0 (frozen) | 0.900 | 0.908 | 0.903 | 0.904 | 10.70 ms | 15.33 MB |
| MobileNetV3 (frozen) | 0.843 | 0.867 | 0.840 | 0.844 | 7.92 ms | 5.83 MB |
| ResNet18 (frozen) | 0.835 | 0.869 | 0.832 | 0.836 | 3.89 ms | 42.65 MB |
| Custom CNN | 0.382 | 0.294 | 0.346 | 0.282 | 3.05 ms | 0.36 MB |

\*Measured on an NVIDIA RTX 4060 Laptop GPU, batch size 1.

### Key findings
- **Fine-tuning is the big win:** un-freezing ResNet18's last block raised test accuracy from **83.5 % → 97.6 %** (+14 points).
- **Transfer learning is essential:** the custom CNN trained from scratch reached only 38 %; 1,160 photos are not enough to learn visual features from zero.
- **Confusion matrix:** only **6 mistakes out of 249**. Sugaey is the most confused variety (mistaken for Sokari, Meneifi and Medjool); the other errors are Galaxy → Meneifi, Nabtat Ali → Meneifi and Sokari → Galaxy — all light-to-medium brown, oval, wrinkled dates. Ajwa (almost black), Medjool, Rutab and Shaishe were classified perfectly.
- **Deployment trade-off:** the fine-tuned ResNet18 is the most accurate and also among the fastest. For a very small app, MobileNetV3 (5.8 MB) is the lightest option but should be fine-tuned first.

### How the competition setting was chosen
Simple hyper-parameter comparison for the fine-tuned ResNet18 (same split):

| Setting | Test accuracy |
|---|---|
| `layer4` un-frozen, 5 epochs | 94.8 % |
| **`layer4` un-frozen, 10 epochs** ✅ | **96.4 %** (97.6 % in the final notebook run) |
| `layer3` + `layer4` un-frozen, 10 epochs | 95.2 % |

Training for more epochs helped; un-freezing more layers did not improve test accuracy on this small dataset. (Small differences between runs come from random GPU operations and augmentation.)

## 🛠️ Technologies Used

| Purpose | Tools |
|---|---|
| Language | Python 3.12 |
| Deep learning | PyTorch, torchvision (ResNet18, MobileNetV3, EfficientNet-B0) |
| GPU | CUDA (NVIDIA RTX 4060) |
| Data & metrics | pandas, NumPy, scikit-learn |
| Visualisation | Matplotlib, Seaborn |
| Images | Pillow, OpenCV (webcam) |
| Deployment | ONNX, ONNX Runtime |
| Dataset download | kagglehub |
| Environment | Jupyter Notebook / VS Code |

## ▶️ How to Run the Project

### 1. Clone the repository
```bash
git clone <this-repo-url>
cd Computer-Vision-Systems-Development-Course
```

### 2. Create an environment and install the packages
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# GPU PyTorch first (pick the CUDA version that matches your driver: https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
# then everything else
pip install -r requirements.txt
```
No NVIDIA GPU? Just run `pip install torch torchvision` — the notebook automatically falls back to the CPU (slower).

### 3. Get the dataset
- **Option A – automatic:** in Step 2 of the notebook, use the `kagglehub.dataset_download(...)` line (a Kaggle account may be required).
- **Option B – manual:** download the dataset from [Kaggle](https://www.kaggle.com/datasets/wadhasnalhamdan/date-fruit-image-dataset-in-controlled-environment), unzip it, and set `path = r"<folder containing the 9 variety folders>"` in Step 2.

### 4. Run the notebook
Open `Date_Fruit_Final_Project.ipynb`, select the environment's kernel and click **Run All**.
- Step 1 should print `Using device: cuda` when the GPU is used.
- **Step 18 (webcam)** opens a camera window — press **Q** to close it and continue.
- Outputs: `best_model.pt` (best PyTorch model) and `date_classifier.onnx` (deployable model).

### Running on Google Colab
Switch the runtime to a **T4 GPU**, keep the `kagglehub` download in Step 2 (with `KAGGLEHUB_CACHE="/content/data"`), set `num_workers=2` in Step 7, and skip Step 18 (webcam is not available in Colab).

## 🚀 Future Improvements

- **Fine-tune all models** (especially MobileNetV3 and EfficientNet-B0) and compare them fairly with the fine-tuned ResNet18.
- **More, and more varied, data:** photos with different backgrounds, lighting, phones and multiple dates per image, so the model works outside the controlled environment.
- **Learning-rate scheduling and early stopping** to train longer without overfitting.
- **Cross-validation** to get more reliable scores on such a small test set (249 photos).
- **Explainability (Grad-CAM)** to show which parts of the date the model looks at.
- **Mobile / web deployment:** use the ONNX model in an Android/iOS app or a web demo (e.g. Streamlit / Gradio), with quantisation to shrink the model.
- **Object detection** (e.g. YOLO) to find and classify several dates in one photo.
