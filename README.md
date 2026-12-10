# Brain Tumor MRI Classification & Grad-CAM Explorer

A research and learning project that explores brain MRI image classification using a fine-tuned **ResNet-18 CNN**, compares it with **Logistic Regression** and **Random Forest** classifiers trained on CNN-extracted features, and presents predictions through a **Gradio** interface with Grad-CAM visual explanations.

> **Important:** This is an educational/research demonstration, not a medical device. It must not be used to diagnose, rule out, or make treatment decisions about a medical condition. Model confidence is not a measure of clinical certainty.

---

## Contents

- [Problem statement](#problem-statement)
- [What this project does](#what-this-project-does)
- [Input and output](#input-and-output)
- [Workflow](#workflow)
- [Models and techniques](#models-and-techniques)
- [Frontend walkthrough](#frontend-walkthrough)
- [Visual results](#visual-results)
- [Dataset](#dataset)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Running and reproducibility notes](#running-and-reproducibility-notes)
- [Limitations](#limitations)

## Problem statement

Brain MRI scans contain complex visual patterns. Reviewing image data and exploring how machine-learning models distinguish different image classes can be useful for academic experimentation. This project builds an image-classification workflow and a visual interface for exploring model predictions and the image regions that influence them.

## What this project does

The supplied training workflow works with four dataset labels:

1. **Glioma**
2. **Meningioma**
3. **No tumor** (`notumor`)
4. **Pituitary**

The project:

- downloads the Brain Tumor MRI dataset using `kagglehub`;
- explores class counts and sample MRI images;
- resizes and normalizes scans for model input;
- trains a ResNet-18 model using transfer learning;
- extracts 512-dimensional CNN features;
- compares Logistic Regression and Random Forest classifiers on those features;
- evaluates models with classification metrics and confusion matrices;
- uses Grad-CAM to visualize image regions that influence the CNN output; and
- includes a Gradio dashboard for uploading an MRI image and exploring a prediction and heatmap.

## Input and output

### Input

- An MRI image uploaded by the user through the Gradio image-upload control.
- The interface converts the image to grayscale, resizes it to **224 × 224**, repeats the grayscale channel into three channels, converts it to a tensor, and applies ImageNet normalization.
- A trained model checkpoint named `best_resnet18.pt` is required by the interface.
- The Logistic Regression and Random Forest model files are optional for the interface.

### Output

- Predicted dataset class.
- Highest class probability, displayed as a confidence percentage.
- Class-probability chart.
- Grad-CAM heatmap overlay showing regions that influenced the selected class score.
- Optional region outline and selectable heatmap colour map / opacity.

The displayed prediction and confidence are model outputs for this dataset and are not a clinical interpretation.


## Method Overview

```mermaid
flowchart TD

    A["10x Genomics Visium<br/>Breast Cancer Tissue Sample"]

    B["Quality Control & Preprocessing<br/>Filtering • Normalization • Log Transformation"]

    C["Highly Variable Gene Selection"]

    D["Gene Expression Matrix"]

    E["PyTorch Autoencoder"]

    F["Latent Gene Expression Features"]

    G["Spatial Coordinates"]

    H["Combine Gene Expression<br/>Features + Spatial Coordinates"]

    I["K-means Clustering"]

    J["Spatial Tissue Regions<br/>& Cluster Identification"]

    K["Marker Gene Ranking"]

    L["Neighbourhood Heterogeneity<br/>Calculation"]

    M["Silhouette Score<br/>& Cluster Evaluation"]

    N["Interactive Flask Dashboard"]

    O["Spatial Cluster Visualization"]

    P["Gene Expression & Boundary Score Views"]

    Q["Spot-level Information<br/>& Marker Gene Panels"]

    R["Final SpatialTME AI<br/>Research Dashboard"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F

    B --> G

    F --> H
    G --> H

    H --> I

    I --> J
    I --> K
    I --> L
    I --> M

    J --> N
    K --> N
    L --> N
    M --> N

    N --> O
    N --> P
    N --> Q

    O --> R
    P --> R
    Q --> R

    classDef input fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:1.5px
    classDef processing fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e,stroke-width:1.5px
    classDef model fill:#ede9fe,stroke:#7c3aed,color:#3b0764,stroke-width:1.5px
    classDef analysis fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:1.5px
    classDef dashboard fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.5px
    classDef output fill:#bbf7d0,stroke:#15803d,color:#14532d,stroke-width:2px

    class A input
    class B,C,D,G,H processing
    class E,F,I model
    class J,K,L,M analysis
    class N,O,P,Q dashboard
    class R output
```


### Training split described in the source

- **Training:** 80% of the dataset's `Training` folder.
- **Validation:** 20% of the `Training` folder, selected with stratification.
- **Testing:** the separate `Testing` folder, held out for final evaluation.

The source uses a fixed random seed (`42`) for the split and model-related reproducibility settings.

## Models and techniques

| Component | Purpose |
|---|---|
| ResNet-18 | Main CNN image classifier, initialized with ImageNet pretrained weights |
| Transfer learning | Initially freezes the pretrained network and trains the final classification layer |
| Fine-tuning | Unfreezes ResNet-18 `layer4` and trains it with the final layer |
| CNN feature extraction | Uses the CNN backbone to produce 512-feature representations |
| Logistic Regression | Baseline classifier trained on extracted CNN features |
| Random Forest | Tree-ensemble classifier trained on extracted CNN features |
| Grad-CAM | Highlights image regions that contribute to a selected CNN class score |

The training source uses two CNN training phases: five epochs for the classification head, followed by five epochs fine-tuning `layer4` and the classification head. The best validation-accuracy checkpoint is saved as `best_resnet18.pt`.

## Frontend walkthrough

The supplied source contains a Gradio dashboard titled **Brain Tumor MRI**.

### Sidebar controls

1. **MRI scan (upload):** select the input image.
2. **Model:** choose the CNN or an available classical model. The classical models appear only when their saved model files are present.
3. **Heatmap target class:** show Grad-CAM for the predicted class or a selected class.
4. **Opacity:** adjust the heatmap overlay strength.
5. **Colors:** choose Green, Jet, Viridis, or Hot.
6. **Region outline:** turn the heatmap contour outline on or off.

### Main result area

The dashboard displays the prediction headline, confidence, MRI with heatmap overlay, a scan thumbnail, a Grad-CAM colour scale, and class probabilities.

## Visual results

The images below are screenshots supplied with this project. They document the interface and analysis outputs; they are not a substitute for independently reproducing the experiment.

### Gradio frontend — green heatmap

![Brain Tumor MRI frontend with green heatmap](assets/frontend-green-preview.webp)

### Gradio frontend — hot heatmap

![Brain Tumor MRI frontend with hot heatmap](assets/frontend-hot-heatmap.webp)

### Gradio frontend — selected glioma heatmap target

![Brain Tumor MRI frontend with glioma heatmap target](assets/frontend-glioma-heatmap.webp)

### Grad-CAM examples

![Grad-CAM example images](assets/gradcam-examples.webp)

### Image intensity analysis

![Violin and scatter plots for image intensity](assets/image-statistics.webp)

### Logistic Regression and Random Forest confusion matrices

![Confusion matrices for Logistic Regression and Random Forest](assets/classical-model-confusion-matrices.webp)

## Dataset

The source code downloads:

- **Dataset:** Brain Tumor MRI Dataset
- **KaggleHub identifier:** `masoudnickparvar/brain-tumor-mri-dataset`
- **Expected folder layout:** `Training/` and `Testing/`, each containing the four class folders.

The dataset is downloaded at runtime by the training workflow. It is not included in this repository.

## Technology stack

- Python
- PyTorch and Torchvision
- ResNet-18
- scikit-learn
- NumPy and pandas
- Matplotlib and Seaborn
- Pillow
- KaggleHub
- Grad-CAM (`grad-cam`)
- Gradio
- Joblib

## Repository structure

```text
brain-tumor-mri-project/
├── assets/
│   ├── frontend-green-preview.webp
│   ├── frontend-hot-heatmap.webp
│   ├── frontend-glioma-heatmap.webp
│   ├── gradcam-examples.webp
│   ├── image-statistics.webp
│   └── classical-model-confusion-matrices.webp
├── brain_tumor_project.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Running and reproducibility notes

### Important note about the uploaded source file

`brain_tumor_project.py` is included **unchanged**, as requested. The uploaded file combines notebook-oriented training content and the Gradio interface in one Python file. It contains Colab/Jupyter-only syntax (including `!pip` commands), so it is not guaranteed to run directly as a normal `.py` script.

For a reproducible run, use the original notebook workflow in Google Colab, execute the training sections in order, and ensure the model artifacts are saved before starting the Gradio interface section. The interface expects:

- `best_resnet18.pt` — required CNN checkpoint
- `lr_model.joblib` — optional Logistic Regression model
- `rf_model.joblib` — optional Random Forest model

The interface section calls `demo.launch(share=IN_COLAB, debug=False)`. In Colab, this requests a share link; outside Colab, it launches locally.

### Dependencies

The `requirements.txt` file lists the main packages imported by the supplied workflow. Install them in an environment compatible with your installed Python, PyTorch, and Torchvision versions:

```bash
python -m pip install -r requirements.txt
```

The dataset download also requires access to KaggleHub and its dataset service.

## Limitations

- The project is based on a public dataset and may not generalize to scans from other hospitals, scanners, populations, or imaging protocols.
- A high softmax confidence score does not establish that a prediction is correct.
- Grad-CAM is a visualization of model sensitivity, not a tumor segmentation mask or proof of clinical reasoning.
- The screenshots are illustrative outputs supplied with the project. They do not establish clinical performance.
- This project is for academic and research demonstration only, not for patient care.
