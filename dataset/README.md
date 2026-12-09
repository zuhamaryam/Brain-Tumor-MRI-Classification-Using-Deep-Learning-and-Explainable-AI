# Dataset

**Dataset:** [Brain Tumor MRI Dataset — Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

The original source downloads the dataset with KaggleHub using:

`masoudnickparvar/brain-tumor-mri-dataset`

The source searches for `Training` and `Testing` directories and loads the class subfolders with `torchvision.datasets.ImageFolder`.

Expected layout:

```text
brain-tumor-mri-dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

The dataset files are not copied into this repository. Download them from the original Kaggle dataset page and follow its terms and attribution requirements.
