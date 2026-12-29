![Toxic Comment Classification](assets/banner.png)

# Toxic Comment Classification

## 1. Project Overview

### Introduction

Online platforms allow users to communicate and share opinions, but they also face a growing challenge: toxic comments that may contain offensive language, threats, insults, or identity-based hate.

This project aims to develop a **Multi-label Toxic Comment Classification System** capable of identifying and classifying toxic content into six different categories. A single comment can belong to multiple categories simultaneously.

In addition to building a classification system, this project explores and compares three different Natural Language Processing (NLP) approaches to understand their performance, efficiency, and practical limitations.

### Problem Statement

Detecting toxic comments is challenging because toxic language can vary significantly in wording, context, and severity. Furthermore, a single comment may contain multiple types of toxic content, making this a Multi-label Classification problem rather than a traditional single-class classification task.

The challenge is not only to achieve accurate predictions but also to understand the trade-offs between model performance, complexity, computational requirements, and model size.

### Project Objectives

The main objectives of this project are:

- Develop a system capable of identifying six categories of toxic comments.
- Implement and compare three different NLP approaches.
- Evaluate the performance of each approach using multiple evaluation metrics.
- Investigate the trade-offs between predictive performance, model size, and computational efficiency.
- Analyze the strengths, weaknesses, and practical limitations of each approach.

### Proposed Approaches

Three different approaches are explored:

1. **Classical Machine Learning:** TF-IDF combined with Logistic Regression.
2. **Deep Learning:** Pre-trained FastText embeddings combined with a Bidirectional GRU (BiGRU).
3. **Transformer-Based Learning:** DeBERTa-v3-base using full fine-tuning for multi-label classification.

The comparison aims to determine whether more complex and resource-intensive architectures necessarily provide better results than simpler and more efficient alternatives.


## 2. Dataset

### Data Source

The project uses the Jigsaw Toxic Comment Classification dataset, obtained from Hugging Face:

[Hugging Face – Jigsaw Toxic Comment Classification](https://huggingface.co/datasets/jhan21/jigsaw-toxic-comment-classification)

The dataset contains 159,571 comments, each annotated with six toxicity-related labels.

### Labels

The six classification categories are:

| Label | Description |
|---|---|
| toxic | General toxic comments |
| severe_toxic | Highly toxic comments |
| obscene | Obscene language |
| threat | Threatening language |
| insult | Insulting comments |
| identity_hate | Identity-based hate speech |

### Multi-label Classification

This project uses a Multi-label Classification approach, where each comment can belong to one or more toxicity categories simultaneously.

Each category is treated as an independent binary prediction task.

### Dataset Splitting

The dataset was divided into three subsets using an 80/10/10 split:

| Split | Samples | Percentage |
|---|---:|---:|
| Training | 127,656 | 80% |
| Validation | 15,957 | 10% |
| Testing | 15,958 | 10% |
| **Total** | **159,571** | **100%** |

The splitting process used `random_state=42` and stratification based on an auxiliary binary label (`any_label`) to maintain a similar proportion of toxic and non-toxic comments across the three subsets.

### Class Distribution

| Label | Number of Positive Samples |
|---|---:|
| toxic | 15,294 |
| severe_toxic | 1,595 |
| obscene | 8,449 |
| threat | 478 |
| insult | 7,877 |
| identity_hate | 1,405 |

The dataset exhibits significant class imbalance, with some categories having considerably fewer positive samples than others. This presents an important challenge for model training and evaluation.


## 3. Model 1 – Classical Machine Learning (TF-IDF + Logistic Regression)

### 3.1 Objective

The first approach explores a classical machine learning method for multi-label toxic comment classification using TF-IDF for text representation and Logistic Regression for classification.

The objective is to establish a lightweight baseline model and evaluate its ability to identify the six toxicity categories.

### 3.2 Text Representation – TF-IDF

The cleaned comments were converted into numerical feature vectors using `TfidfVectorizer`.

The following configuration was used:

| Parameter | Value |
|---|---|
| max_features | 10,000 |
| sublinear_tf | True |
| Input Text | Cleaned Text |

The vectorizer was fitted exclusively on the training data, while the validation and test sets were transformed using the same fitted vectorizer to prevent data leakage.

The resulting feature matrices had the following dimensions:

| Dataset | Samples | Features |
|---|---:|---:|
| Training | 127,656 | 10,000 |
| Validation | 15,957 | 10,000 |
| Testing | 15,958 | 10,000 |

The training matrix had a non-zero density of only 0.395%, demonstrating the sparse nature of TF-IDF representations.

### 3.3 Model Architecture

Since the task involves six independent toxicity labels, six separate Logistic Regression classifiers were trained, with each classifier responsible for predicting one category.

The following configuration was used:

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression |
| Number of Classifiers | 6 |
| C | 4 |
| Solver | liblinear |
| Max Iterations | 1,000 |
| Input Features | 10,000 |

Each classifier produces a probability score for its corresponding label.

### 3.4 Training Strategy

The six classifiers were independently trained using the TF-IDF training matrix and their corresponding binary labels.

The fitted vectorizer and classifiers were saved together using Joblib for later inference and evaluation.

### 3.5 Threshold Optimization

Instead of relying exclusively on the default classification threshold of 0.5, threshold optimization was performed independently for each label.

The process involved:

1. Generating prediction probabilities on the validation set.
2. Using the Precision-Recall Curve to evaluate different classification thresholds.
3. Selecting the threshold that maximized the F1-score for each label.
4. Applying the selected thresholds to the test set for final evaluation.

This approach allowed each classifier to use a threshold suited to its corresponding label while keeping the test set completely separate from the threshold selection process.

### 3.6 Validation Results

The following results were obtained on the validation set using the default threshold of 0.5:

| Label | ROC AUC | F1-score |
|---|---:|---:|
| Toxic | 0.9707 | 0.7600 |
| Severe Toxic | 0.9849 | 0.3981 |
| Obscene | 0.9826 | 0.7702 |
| Threat | 0.9861 | 0.2388 |
| Insult | 0.9783 | 0.6928 |
| Identity Hate | 0.9717 | 0.4216 |
| **Macro Mean** | **0.9790** | **0.5469** |

### 3.7 Test Results – Threshold Optimization

The optimized thresholds were selected using the validation set and subsequently evaluated on the test set.

| Label | Optimized Threshold | F1 (0.5) | F1 (Optimized) |
|---|---:|---:|---:|
| Toxic | 0.364 | 0.7735 | 0.7826 |
| Severe Toxic | 0.314 | 0.3740 | 0.4830 |
| Obscene | 0.247 | 0.7891 | 0.8028 |
| Threat | 0.083 | 0.4308 | 0.5439 |
| Insult | 0.266 | 0.6808 | 0.7188 |
| Identity Hate | 0.217 | 0.3713 | 0.4250 |
| **Macro Mean** | **0.2485** | **0.5699** | **0.6260** |

### 3.8 Experimental Findings

Several observations emerged from this experiment:

- The model achieved a strong average ROC AUC of 0.9790 on the validation set.
- Performance varied across labels, reflecting the challenges associated with class imbalance.
- Threshold optimization improved the average test F1-score from 0.5699 to 0.6260.
- The most noticeable improvement was observed in the `threat` category, where F1 increased from 0.4308 to 0.5439.
- TF-IDF provided a sparse and computationally efficient representation of the text, making it suitable for classical machine learning.

The experiment demonstrates that a relatively simple machine learning architecture can provide a strong baseline for multi-label toxic comment classification.


## 4. Model 2 – Deep Learning with FastText

### 4.1 Objective

The second approach explores the use of pre-trained FastText word embeddings combined with a Bidirectional GRU (BiGRU) network.

The objective is to capture semantic and sequential information from comments while maintaining a relatively lightweight architecture compared to large Transformer-based models.

### 4.2 FastText Embeddings Preparation

Pre-trained FastText embeddings were used to initialize the embedding layer.

A vocabulary was constructed using words from the training set only, with word indices assigned according to word frequency.

The embedding matrix was prepared and saved separately, along with the corresponding word index mapping.

The saved artifacts were loaded during model development:

- `emb_matrix.npy`: FastText embedding matrix.
- `word_index.json`: Vocabulary and word-to-index mapping.

The vocabulary was built using training data only, while validation and test texts were transformed using the existing vocabulary. Unseen words were mapped to a dedicated `<UNK>` token.

### 4.3 Text Tokenization and Padding

Each comment was converted into a sequence of integer token IDs.

The following settings were used:

| Parameter | Value |
|---|---|
| Maximum Sequence Length | 200 |
| Embedding Dimension | 300 |
| Padding | Post-padding |
| Truncation | Post-truncation |
| Unknown Token | `<UNK>` |
| Padding Token | `<PAD>` |

Sequences longer than 200 tokens were truncated, while shorter sequences were padded to a fixed length.

### 4.4 Model Architecture

Two architectural versions were explored.

**Version 1 – Initial BiGRU Architecture**

The initial model consisted of:

1. Pre-trained FastText Embedding Layer (300 dimensions).
2. Bidirectional GRU with 96 units per direction.
3. Dropout (0.3).
4. Dense Layer (128 units, ReLU).
5. Dropout (0.3).
6. Output Layer (6 units, Sigmoid).

The embedding layer was kept frozen during training to preserve the pre-trained FastText representations.

**Version 2 – BiGRU with Masked Max-Mean Pooling**

The second version introduced an architectural improvement:

1. Pre-trained FastText Embedding Layer (300 dimensions).
2. Dropout (0.3).
3. Bidirectional GRU with 96 units per direction and `return_sequences=True`.
4. Custom Masked Max-Mean Pooling Layer.
5. Dropout (0.3).
6. Output Layer (6 units, Sigmoid).

The custom pooling layer combines two representations:

- **Masked Max Pooling:** Captures the strongest feature activations across the sequence.
- **Masked Mean Pooling:** Captures the average representation of valid tokens.

Padding positions are excluded from both operations to avoid introducing artificial information into the pooled representation.

The two representations are concatenated before classification.

### 4.5 Training Strategy

Both versions use a multi-label classification setup with:

- Optimizer: Adam.
- Learning Rate: 0.001.
- Loss Function: Binary Cross-Entropy.
- Output Activation: Sigmoid.
- Evaluation Metric During Training: Multi-label AUC.

Gradient clipping using `clipnorm=1.0` was also introduced in the second version.

### 4.6 Experimental Results

The two architectural versions were evaluated using the following reported test metrics:

| Metric | Version 1 | Version 2 |
|---|---:|---:|
| Micro F1 | 0.7662 | **0.7712** |
| Macro F1 | **0.6542** | 0.6532 |
| Micro AUC | 0.9890 | **0.9894** |
| Macro AUC | 0.9855 | **0.9867** |

### 4.7 Experimental Findings

The second architecture achieved improvements in Micro F1, Micro AUC, and Macro AUC, while Macro F1 decreased slightly.

This suggests that combining masked max and mean pooling can provide a useful alternative to relying solely on the final BiGRU representation.

However, the improvements were relatively small, highlighting that architectural modifications do not necessarily lead to substantial gains across all evaluation metrics.

The experiment also demonstrates that a FastText-based deep learning architecture can achieve competitive results without relying on a large Transformer model.



## 5. Model 3 – Transformer (DeBERTa-v3-base)

### 5.1 Objective

The third approach uses DeBERTa-v3-base, a pre-trained Transformer model, to perform multi-label toxic comment classification.

Unlike the previous approaches, this model uses contextual representations to capture relationships between words and understand their meaning within the context of the entire comment.

The objective is to investigate whether a Transformer-based architecture can improve classification performance, particularly for challenging and underrepresented toxicity categories.

### 5.2 Model and Tokenizer

The pre-trained model and tokenizer were loaded from Microsoft:

- Model: `microsoft/deberta-v3-base`
- Tokenizer: `AutoTokenizer`
- Loading configuration: `use_fast=False`
- Model loading: `TFAutoModel`

The model configuration:

| Parameter | Value |
|---|---:|
| Hidden Size | 768 |
| Transformer Layers | 12 |
| Attention Heads | 12 |
| Vocabulary Size | 128,100 |
| Maximum Positions | 512 |

### 5.3 Text Preprocessing and Tokenization

Unlike the TF-IDF and FastText approaches, DeBERTa was trained using the original `comment_text` without applying the custom text-cleaning function.

This preserves the original text characteristics, including punctuation, capitalization, and other textual information that may contribute to contextual understanding.

The tokenizer converted comments into token IDs and attention masks using the following configuration:

| Parameter | Value |
|---|---|
| Maximum Sequence Length | 128 |
| Truncation | Enabled |
| Padding | `max_length` |
| Output Format | TensorFlow tensors |
| Input Text | Original comment text |

Comments longer than 128 tokens were truncated, while shorter comments were padded to the same length.

### 5.4 Model Architecture

The architecture consists of the pre-trained DeBERTa encoder followed by a lightweight classification head.

**Architecture:**

1. Input Layer:
   - `input_ids` with sequence length 128.
   - `attention_mask` with sequence length 128.

2. DeBERTa Encoder:
   - 12 Transformer layers.
   - Hidden representation size of 768.

3. CLS Representation:
   - Extracted the first token representation from `last_hidden_state` using `outputs.last_hidden_state[:, 0, :]`.

4. Classification Head:
   - Dropout (0.3).
   - Dense layer with 6 output units and linear activation.

The model produces six logits, one for each toxicity category. These logits are used with binary cross-entropy configured with `from_logits=True`.

### 5.5 Training Strategy

The model was trained using end-to-end fine-tuning, allowing the pre-trained DeBERTa encoder and classification head to update their weights during training.

The training configuration:

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Weight Decay | 0.01 |
| Loss Function | Binary Cross-Entropy |
| From Logits | True |
| Batch Size | 8 |
| Maximum Epochs | 3 |
| Early Stopping | Enabled |
| Early Stopping Patience | 2 |
| Restore Best Weights | True |

A multi-label AUC metric was used during training and validation.

### 5.6 Evaluation – Default Threshold

The first evaluation used the default classification threshold of 0.5.

**Validation Results:**

| Label | F1-score | ROC AUC |
|---|---:|---:|
| Toxic | 0.8174 | 0.9859 |
| Severe Toxic | 0.2889 | 0.9912 |
| Obscene | 0.8330 | 0.9913 |
| Threat | 0.5567 | 0.9837 |
| Insult | 0.7460 | 0.9878 |
| Identity Hate | 0.5774 | 0.9878 |
| **Macro Average** | **0.6366** | **0.9879** |
| **Micro Average** | **0.7776** | **0.9909** |

**Test Results:**

| Label | F1-score | ROC AUC |
|---|---:|---:|
| Toxic | 0.8285 | 0.9858 |
| Severe Toxic | 0.3590 | 0.9874 |
| Obscene | 0.8300 | 0.9929 |
| Threat | 0.6481 | 0.9939 |
| Insult | 0.7725 | 0.9884 |
| Identity Hate | 0.4845 | 0.9864 |
| **Macro Average** | **0.6538** | **0.9891** |
| **Micro Average** | **0.7868** | **0.9912** |

### 5.7 Threshold Optimization

To improve classification performance, threshold optimization was performed independently for each label using the validation set.

The selected thresholds were then applied to the test set without using test labels for threshold selection.

**Optimized Thresholds:**

| Label | Selected Threshold |
|---|---:|
| Toxic | 0.4301 |
| Severe Toxic | 0.1747 |
| Obscene | 0.5299 |
| Threat | 0.2608 |
| Insult | 0.3334 |
| Identity Hate | 0.2925 |

**Validation Results – Optimized Thresholds:**

| Label | F1-score | ROC AUC |
|---|---:|---:|
| Toxic | 0.8225 | 0.9859 |
| Severe Toxic | 0.4934 | 0.9912 |
| Obscene | 0.8359 | 0.9913 |
| Threat | 0.5827 | 0.9837 |
| Insult | 0.7583 | 0.9878 |
| Identity Hate | 0.6233 | 0.9878 |
| **Macro Average** | **0.6860** | **0.9880** |
| **Micro Average** | **0.7801** | **0.9909** |

**Test Results – Optimized Thresholds:**

| Label | F1-score | ROC AUC |
|---|---:|---:|
| Toxic | 0.8287 | 0.9858 |
| Severe Toxic | 0.5646 | 0.9874 |
| Obscene | 0.8312 | 0.9929 |
| Threat | 0.5630 | 0.9939 |
| Insult | 0.7657 | 0.9884 |
| Identity Hate | 0.5514 | 0.9864 |
| **Macro Average** | **0.6841** | **0.9891** |
| **Micro Average** | **0.7835** | **0.9912** |

### 5.8 Experimental Findings

Several important observations emerged from this experiment:

- DeBERTa achieved strong ROC AUC results, reaching 0.9891 Macro AUC and 0.9912 Micro AUC on the test set.
- Threshold optimization improved the test Macro F1-score from 0.6538 to 0.6841.
- The largest improvement was observed in the `severe_toxic` category, where F1 increased from 0.3590 to 0.5646.
- The `identity_hate` category also improved from 0.4845 to 0.5514.
- However, the `threat` category experienced a decrease in F1-score after threshold optimization, highlighting that optimizing individual validation thresholds does not guarantee improvements for every category on unseen data.
- The ROC AUC values remained unchanged because threshold optimization changes classification decisions, not the underlying prediction probabilities.

This experiment demonstrates the effectiveness of contextual Transformer representations for multi-label toxic comment classification, while also highlighting the importance of selecting appropriate classification thresholds.


## 6. Model Comparison

### 6.1 Objective

This section compares the three trained models under identical conditions: the same test set, the same metrics, and the same threshold selection procedure. Beyond predictive quality, it measures model size and inference speed to expose the trade-offs between performance and cost.

### 6.2 Evaluation Setup

- All three models were loaded from their saved files and evaluated on the same test set (15,958 comments).
- Each model received the input format it was trained on: cleaned text for TF-IDF and BiGRU, and original text for DeBERTa.
- Per-label thresholds were selected on the validation set using the Precision-Recall curve (maximizing F1), then applied to the test set, for every model.
- Inference time was measured on 1,000 test comments (median of 5 runs after a warm-up run), both for the model alone and end-to-end, which includes text cleaning and tokenization.
- Hardware used for timing: **AMD Ryzen 7 CPU, 16 GB RAM, NVIDIA GeForce RTX 4060 (8 GB VRAM)**.

### 6.3 Results

#### Figure 1 – Overall Metrics

![Overall Metrics](outputs/4_comparison/overall_metrics.png)

Compares the three models on Macro F1, Micro F1, and Macro PR-AUC. Macro metrics treat all labels equally, so they reflect performance on the rare categories, while Micro F1 reflects overall performance across all predictions.

#### Figure 2 – Per-label F1

![Per-label F1](outputs/4_comparison/per_label_f1.png)

Shows the F1-score of each model for each of the six labels. It reveals which model handles which category best, especially the rare ones such as `threat` and `severe_toxic`.

#### Figure 3 – Precision-Recall Curves

![PR Curves](outputs/4_comparison/pr_curves.png)

Precision-Recall curves for every label, with the PR-AUC of each model in the legend. This is the most informative view under class imbalance, since it does not depend on a single threshold and is not inflated by the large number of negative samples.

#### Figure 4 – Efficiency

![Efficiency](outputs/4_comparison/efficiency.png)

Compares model file size, inference time per 1,000 comments, and single-comment latency, using a logarithmic scale because the differences between models span orders of magnitude.

#### Figure 5 – Performance vs Cost

![Trade-off](outputs/4_comparison/tradeoff.png)

Summarizes the trade-off in one view: the x-axis is inference time, the y-axis is Macro F1, and the bubble size is model size. Models closer to the top-left corner offer better performance at lower cost.

> **Note on model sizes.** The Keras models (BiGRU and DeBERTa) were saved as `.keras` files, which store not only the weights but also the model configuration and the optimizer state, so the file sizes in the table are larger than the weights alone. TF-IDF + Logistic Regression was saved with Joblib and contains the six classifiers together with the fitted vectorizer. The actual size of the weights (parameters × 4 bytes, FP32) is:
>
> | Model | Parameters | Weights Size (FP32) | Saved File Size |
> |---|---:|---:|---:|
> | TF-IDF + LogReg | 0.06M | ≈ 0.46 MB (float64) | 0.81 MB |
> | FastText + BiGRU | 3.23M | ≈ 12.3 MB | 74.99 MB |
> | DeBERTa-v3-base | 183.84M | ≈ 701 MB | 2,104.50 MB |
>
> The ratio between the models is therefore much smaller than the saved file sizes suggest, though DeBERTa remains about 57x larger than BiGRU in actual weights.


## 7. Conclusion

This project explored three different approaches to multi-label toxic comment classification, ranging from classical machine learning to deep learning and Transformer-based architectures.

Through these experiments, we investigated how different text representation techniques and model architectures affect classification performance, particularly when dealing with imbalanced data and multiple toxicity categories.

One of the key takeaways is that **a more complex model does not always mean a better practical solution**. While DeBERTa-v3-base offers powerful contextual representations, the FastText + BiGRU approach demonstrates that a considerably smaller architecture can achieve competitive results with lower computational requirements. Meanwhile, TF-IDF + Logistic Regression provides a lightweight and effective baseline.

The project also highlighted the importance of threshold optimization in multi-label classification, showing that selecting an appropriate threshold for each category can significantly influence F1-score performance.

For transparency and further analysis, the `outputs/4_comparison/` directory contains CSV files with detailed comparison results and evaluation data. The README presents selected visualizations from these results to make the findings easier to understand and explore.

Ultimately, this project demonstrates the importance of evaluating machine learning models beyond accuracy alone, considering performance, model size, computational cost, and practical usability when choosing an appropriate solution.
