# Sentiment Analysis Using Natural Language Processing

## Course
COMP-672 – Speech and Language Processing

## Project Overview
This project develops a machine learning system to classify IMDb movie reviews as positive or negative using Natural Language Processing (NLP).

The project compares two TF-IDF feature extraction approaches with Logistic Regression:

1. Unigram TF-IDF + Logistic Regression (Baseline Model)
2. Unigram-Bigram TF-IDF + Logistic Regression (Comparison Model)

## Research Question
Does adding bigram features to unigram TF-IDF improve sentiment classification performance?

## Dataset
- **Dataset:** IMDb Large Movie Review Dataset
- **Total reviews:** 50,000
- **Original training reviews:** 25,000
- **Official test reviews:** 25,000
- **Classes:** Positive and Negative

The original training dataset was divided into:
- Training subset: 21,250 reviews
- Validation set: 3,750 reviews
- Official test set: 25,000 reviews

A stratified split with `random_state=42` was used to maintain class balance.

**Dataset source:** https://ai.stanford.edu/~amaas/data/sentiment/

## Technologies and Libraries
- Python
- Google Colab
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- NLTK

## Methodology
1. Dataset loading and exploration
2. Text preprocessing and cleaning
3. Stratified training and validation split
4. TF-IDF feature extraction
5. Logistic Regression model training
6. Unigram and unigram-bigram model comparison
7. Held-out test-set evaluation
8. Confusion matrix visualization
9. Misclassified review analysis
10. Paired bootstrap confidence interval analysis

## Results

### Validation and Test Performance

| Model | Validation Accuracy | Test Accuracy |
|---|---:|---:|
| Unigram + Logistic Regression | 89.57% | 88.50% |
| Unigram-Bigram + Logistic Regression | 90.11% | 89.31% |

The Unigram-Bigram model achieved better accuracy on both validation and test datasets.

On the held-out test set, the bigram model improved accuracy by **0.81 percentage points** compared with the unigram baseline.

### Paired Bootstrap Analysis

A paired bootstrap analysis with 1,000 iterations was conducted to evaluate the difference in Macro F1 scores between the two models.

- Baseline Macro F1: 0.88236
- Unigram-Bigram Macro F1: 0.89312
- Mean Macro F1 improvement: 0.01072
- 95% confidence interval: 0.00819 to 0.01324

The confidence interval does not include zero, providing evidence of improved Macro F1 performance for the unigram-bigram model on the evaluated test sample.

## How to Run
1. Open the project notebook in Google Colab.
2. Run the notebook cells in order.
3. Download and extract the IMDb dataset when prompted by the notebook code.
4. Execute the preprocessing, training, evaluation, and analysis sections.

## Limitations
The models use TF-IDF and Logistic Regression, so they may not fully understand sarcasm, context, complex negation, or mixed opinions. The results are limited to the IMDb movie review dataset and may not generalize to other text domains.

## Author
Anil Kumar Nalabothu
Student Project – COMP-672

Student Project – COMP-672
