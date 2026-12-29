# DeBERTa-v3-base – Toxic Comment Classification

## Model Overview

This directory contains the evaluation results and related outputs for the DeBERTa-v3-base model developed for the Toxic Comment Classification project.

The trained model is hosted on Hugging Face rather than being stored in this GitHub repository due to its large file size.

## Download the Model

You can access and download the trained model from Hugging Face:

**[DeBERTa-v3-base – Toxic Comments](https://huggingface.co/KHD611/DeBERTa-v3-Toxic-Comments)**

## Load the Model

You can load the model directly using Keras:

```python
import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras

model = keras.saving.load_model(
    "hf://KHD611/DeBERTa-v3-Toxic-Comments"
)
```

## Model Details

- **Base Model:** microsoft/deberta-v3-base
- **Architecture:** Transformer Encoder
- **Task:** Multi-Label Text Classification
- **Number of Labels:** 6
- **Hidden Size:** 768
- **Maximum Sequence Length:** 128
- **Fine-Tuning:** Full Fine-Tuning

### Target Labels

1. toxic
2. severe_toxic
3. obscene
4. threat
5. insult
6. identity_hate

## Notes

- The model is hosted externally on Hugging Face to avoid uploading large model files to GitHub.
- The CSV files in this directory contain selected evaluation results.
- The tokenizer is based on `microsoft/deberta-v3-base`.
