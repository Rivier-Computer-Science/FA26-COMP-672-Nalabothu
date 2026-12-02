# Sentiment Analysis Using Natural Language Processing

## Course
COMP-672 – Speech and Language Processing

## Project Overview
This project develops a machine learning system to classify IMDb movie reviews as positive or negative using Natural Language Processing (NLP).

The project compares two TF-IDF feature extraction approaches with Logistic Regression:
1. Unigram TF-IDF + Logistic Regression (Baseline Model)
2. Unigram + Bigram TF-IDF + Logistic Regression (Comparison Model)

## Research Question
Does adding bigram features to unigram TF-IDF improve sentiment classification performance?

## Dataset
- Dataset: IMDb Large Movie Review Dataset
- Total reviews: 50,000
- Training reviews: 25,000
- Testing reviews: 25,000
- Classes: Positive and Negative

Dataset source: https://ai.stanford.edu/~amaas/data/sentiment/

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
3. Training and validation split
4. TF-IDF feature extraction
5. Logistic Regression model training
6. Model comparison
7. Test-set evaluation
8. Confusion matrix visualization
9. Misclassified review analysis
10. Paired bootstrap confidence interval analysis

## Results

| Model | Validation Accuracy | Test Accuracy |
|---|---:|---:|
| Unigram + Logistic Regression | 89.39% | 88.148% |
| Unigram + Bigram + Logistic Regression | 89.68% | 89.10% |

The Unigram + Bigram model achieved better accuracy on both validation and test datasets.

The paired bootstrap analysis estimated a mean Macro F1 improvement of approximately 0.00843, with a 95% confidence interval from 0.00596 to 0.01089.

## How to Run
1. Open the project notebook in Google Colab.
2. Run the notebook cells in order.
3. Download and extract the IMDb dataset when prompted by the notebook code.
4. Execute the preprocessing, training, evaluation, and analysis sections.

## Limitations
The models use TF-IDF and Logistic Regression, so they may not fully understand sarcasm, context, complex negation, or mixed opinions. The results are limited to the IMDb movie review dataset.

## Author
Anil Kumar Nalabothu - Student Project – COMP-672
