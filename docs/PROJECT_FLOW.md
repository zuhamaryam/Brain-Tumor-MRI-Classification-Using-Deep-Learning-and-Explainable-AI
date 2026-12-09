# Project flow

```text
Kaggle Brain Tumor MRI Dataset
            |
            v
   Training / Testing folders
            |
            v
      Image exploration
            |
            v
      Image preprocessing
            |
            v
   Stratified train-validation split
            |
            v
        ResNet-18
            |
            v
   Train classifier head (5 epochs)
            |
            v
     Fine-tune layer4 (5 epochs)
            |
            v
    Best validation checkpoint
            |
            +---------------------+
            |                     |
            v                     v
      CNN evaluation       CNN feature extraction
                                  |
                          +-------+-------+
                          |               |
                          v               v
                    Logistic Reg.    Random Forest
                          |               |
                          +-------+-------+
                                  |
                                  v
                         Test metric comparison
                                  |
                                  v
                      Confusion matrix / Grad-CAM
```

This diagram describes the workflow documented in the uploaded source. The GitHub `frontend/` and `backend/` folders are documentation-only boundaries; the original code remains together in the preserved source file.
