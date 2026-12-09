# Brain Tumor MRI Classification Using Deep Learning

**A deep-learning research project using ResNet-18, transfer learning, traditional machine-learning comparisons and Grad-CAM visualisation.**

> **Academic-use note:** This project is for learning and research demonstration. It is not a medical device and must not be used to diagnose a person or guide treatment. MRI scans must be interpreted by qualified medical professionals.

## 1. Project idea

This project explores the classification of brain MRI images into the four labels available in the dataset. It uses a ResNet-18 convolutional neural network (CNN), compares its performance with Logistic Regression and Random Forest models trained on CNN features, and includes Grad-CAM visualisation code to inspect image regions that influence a CNN prediction.

## 2. Problem being explored

Brain MRI image classification is an image-recognition task. This project studies whether transfer learning can learn useful image features and distinguish the dataset's four categories. It also compares different model approaches and visualises aspects of the CNN's predictions.

## 3. Dataset classes

The source code uses the class folders discovered by `torchvision.datasets.ImageFolder`:

- Glioma (`glioma`)
- Meningioma (`meningioma`)
- No Tumor (`notumor`)
- Pituitary (`pituitary`)

The exact class ordering is taken from the dataset folder order in the code.

![Sample MRI scans from each class](results/eda/sample_mri_scans.png)

*Sample MRI scans from each of the four classes, as shown in the project's exploratory plots.*

## 4. Method used in the uploaded code

### ResNet-18

- Uses a ResNet-18 architecture with pretrained ImageNet weights.
- Replaces the final fully connected layer for the four dataset classes.
- Trains the classifier head while the pretrained feature layers are frozen.
- Then unfreezes `layer4` and fine-tunes it together with the classifier head.
- Saves the checkpoint with the best validation accuracy as `best_resnet18.pt`.

### Comparison models

The uploaded workflow also compares:

1. CNN (ResNet-18, fine-tuned)
2. Logistic Regression on CNN features
3. Random Forest on CNN features

The evaluation workflow calculates accuracy, macro precision, macro recall, macro F1-score and one-vs-rest ROC-AUC, and includes confusion-matrix and per-class comparison plots.

### Explainability

The uploaded source includes Grad-CAM code targeting the last block of ResNet-18 (`model.layer4[-1]`).

![Grad-CAM examples from the test set](results/gradcam/gradcam_examples.png)

*Grad-CAM examples. Each panel shows the actual label and the model's prediction. Two of the four examples are misclassified (marked WRONG), which is useful to keep in mind when reading the heatmaps.*

> **Reading Grad-CAM:** A heatmap shows where the network's activations were strongest for a chosen class. It is an inspection aid, not proof that the model relies on clinically meaningful features.

## 5. Exploratory data analysis

Simple image statistics were computed per class to check how the classes differ in brightness and contrast.

![Violin plot and scatter plot of image intensity statistics](results/eda/intensity_violin_scatter.png)

*Left: mean intensity per class. Right: mean intensity against standard deviation (a rough contrast measure) for each image. The classes overlap considerably, so intensity alone is not a reliable way to separate them.*

## 6. Learning curves supplied with the project

The following graph was supplied with the project and is included unchanged:

![ResNet-18 training and validation learning curves](results/learning_curves/resnet18_learning_curves.webp)

The graph shows training and validation loss and accuracy over 10 epochs. The dashed vertical line marks the start of fine-tuning. The plotted accuracy values approach 0.99 near the end of the run. **These are learning-curve values, not a substitute for the final held-out test accuracy.** Do not report a final test score until it has been read from the actual test evaluation output.

## 7. Test results: confusion matrices

![Confusion matrices for Logistic Regression and Random Forest on the test set](results/confusion_matrices/lr_rf_confusion_matrices.png)

*Test-set confusion matrices for the two classical classifiers trained on CNN features. Rows are the actual class and columns are the predicted class.*

Each class has 400 test images, so 1,600 in total. The counts below are read from the plots above:

| Model | Correct (diagonal total) | Test accuracy (derived from plot) | Glioma recall |
|---|---|---|---|
| Logistic Regression | 1511 / 1600 | 94.4% | 325 / 400 (81.3%) |
| Random Forest | 1504 / 1600 | 94.0% | 320 / 400 (80.0%) |

The accuracies are calculated from the confusion-matrix counts shown in the plot. Check them against the exported `model_comparison.csv` before quoting them as final results.

The main error pattern in both models is glioma being predicted as meningioma (46 and 45 cases) or as no tumor (25 and 33 cases). The No Tumor and Pituitary classes are recognised almost perfectly.

## 8. Frontend: Gradio explorer

The project includes a Gradio interface for uploading an MRI scan, choosing a model, selecting a Grad-CAM target class and adjusting the heatmap overlay.

![Frontend screenshot: prediction with heatmap target set to the predicted class](docs/images/ui_predicted_class_heatmap.png)

*The interface showing a prediction of "No tumor" with the heatmap target set to the predicted class. The Grad-CAM overlay and the class probability bars are displayed on the right.*

![Frontend screenshot: heatmap target set to Glioma for a No-tumor prediction](docs/images/ui_glioma_target_heatmap.png)

*The same scan with the heatmap target changed to Glioma. The model predicted "No tumor" with 99.9% confidence, so this heatmap shows where the network responded to the Glioma class, not the reason for the prediction. Switching the target class is useful for comparison, but it should not be read as a diagnosis.*

![Frontend screenshot: green heatmap overlay with region outline](docs/images/ui_green_overlay.png)

*Heatmap colour and region-outline options. The colour map and outline are display settings only and do not change the model's prediction.*

## 9. Project workflow

```text
Brain Tumor MRI Dataset
          |
          v
   Load Training and Testing folders
          |
          v
   Explore images and class counts
          |
          v
   Preprocess MRI images
   grayscale -> 3 channels -> 224 x 224 -> normalize
          |
          v
   Stratified train / validation split
          |
          v
   ResNet-18 transfer learning
   Phase 1: train classifier head
          |
          v
   Phase 2: fine-tune layer4
          |
          v
   Load best validation checkpoint
          |
          +-------------------------------+
          |                               |
          v                               v
   CNN test evaluation           Extract CNN features
                                          |
                                 +--------+--------+
                                 |                 |
                                 v                 v
                         Logistic Regression  Random Forest
                                 |                 |
                                 +--------+--------+
                                          |
                                          v
                               Compare test metrics
                                          |
                                          v
                            Confusion matrix / Grad-CAM / Gradio UI
```

## 10. Repository structure

```text
brain-tumor-mri-research/
├── frontend/
│   └── README.md
├── backend/
│   └── README.md
├── training/
│   └── README.md
├── dataset/
│   └── README.md
├── models/
│   └── README.md
├── results/
│   ├── eda/
│   │   ├── sample_mri_scans.png
│   │   └── intensity_violin_scatter.png
│   ├── learning_curves/
│   │   └── resnet18_learning_curves.webp
│   ├── model_comparison/
│   ├── confusion_matrices/
│   │   └── lr_rf_confusion_matrices.png
│   └── gradcam/
│       └── gradcam_examples.png
├── docs/
│   ├── images/
│   │   ├── ui_predicted_class_heatmap.png
│   │   ├── ui_glioma_target_heatmap.png
│   │   └── ui_green_overlay.png
│   └── PROJECT_FLOW.md
├── notebooks/
│   └── brain_tumor_project.py
├── requirements.txt
├── .gitignore
└── README.md
```

**Important:** `frontend/` and `backend/` are separate GitHub folders, but the working Gradio UI and model logic are still in the preserved original source file. The code has not been split into standalone modules. The `.gitignore` allows generated `.pt`, `.pth`, and `.joblib` model files to be uploaded.

The folder separation is for GitHub navigation only. The original uploaded Python source is preserved as one file. Its frontend and model/inference code have not been extracted, rewritten or modified into separate modules.

## 11. Frontend and backend locations in the original source

- **Frontend:** The Gradio interface is in the final section of `notebooks/brain_tumor_project.py`, under the comment `Brain Tumor MRI Explorer`. It includes the upload interface, prediction display and Grad-CAM-related visualisation controls.
- **Model and prediction logic:** The same source file defines the ResNet-18 model, loads the checkpoint and defines prediction functions used by the interface.
- The `frontend/` and `backend/` folders contain notes identifying these locations. They do not contain replacement implementations.

## 12. Dataset download

Dataset used by the source: [Brain Tumor MRI Dataset on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).

The uploaded source uses KaggleHub with the dataset identifier `masoudnickparvar/brain-tumor-mri-dataset`. See `dataset/README.md` for the expected folder layout. The dataset itself is not included in this GitHub repository.

## 13. Training and running the project

The original uploaded file is a Colab-exported Python source containing notebook-specific sections and more than one appended workflow/UI section. It is preserved as supplied. **Do not assume that the complete file can be run as a plain `.py` script from top to bottom.** Follow the notebook execution order and run the relevant cells/sections in the environment in which the original work was developed. See `training/README.md`.

The uploaded source expects generated model artifacts such as:

- `best_resnet18.pt`
- `lr_model.joblib`
- `rf_model.joblib`
- `model_comparison.csv` / `BrainScan_ML_Results.csv`

These generated artifacts are not silently fabricated or included if they were not part of the supplied files. Add your actual trained outputs to `models/` and `results/` after generating them.

## 14. Results and accuracy reporting

The supplied material includes:

- the ResNet-18 learning-curve image,
- the Logistic Regression and Random Forest test confusion matrices,
- Grad-CAM examples,
- exploratory intensity plots,
- screenshots of the Gradio interface.

The accuracy figures in Section 7 are derived from the confusion-matrix counts in the supplied plot. No separate verified metric table (such as a CSV export) was included, so the README does not state a final CNN test accuracy or a model-comparison winner.

When available, upload the actual `model_comparison.csv` and per-class metric outputs to `results/model_comparison/`. Copy reported metrics from those outputs exactly; do not estimate them from the learning-curve graph.

## 15. How to add screenshots and result images on GitHub

1. Open the repository on GitHub.
2. Open the folder where the image belongs, such as `results/gradcam/`.
3. Choose **Add file → Upload files**.
4. Drag the image into the upload area.
5. Enter a commit message, for example `Add Grad-CAM output images`.
6. Choose **Commit changes**.
7. Reference the uploaded image in Markdown using its repository-relative path, for example:

   ```markdown
   ![Grad-CAM example](results/gradcam/gradcam_examples.png)
   ```

## 16. Limitations

- Performance on a public dataset does not establish performance on scans from other hospitals or scanners.
- Validation accuracy is not the same as held-out test accuracy.
- Model probability scores are not calibrated medical certainty. The 99.9% confidence shown in the interface is the model's softmax output, not a measure of diagnostic certainty.
- Grad-CAM is an inspection aid and does not prove that a model uses clinically meaningful features. Heatmaps for a class the model did not predict do not explain the prediction.
- Misclassified examples (Section 4 and Section 7) show that the model makes errors, especially between Glioma and other classes.
- This project is an academic image-classification experiment, not a clinical diagnostic system.

## 17. Technologies visible in the uploaded source

Python, PyTorch, Torchvision, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, Pillow, KaggleHub, Grad-CAM and Gradio.

---

**Project areas:** Deep Learning · Brain MRI Image Classification · Transfer Learning · Model Comparison · Explainable AI
