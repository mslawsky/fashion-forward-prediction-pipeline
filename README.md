# Fashion Forward Forecasting: Predicting Product Recommendations from Customer Reviews 👗

An end-to-end scikit-learn pipeline that predicts whether a shopper would recommend a product. It uses her review, her age and the product details. It was built for StyleSense, a fast-growing online women's clothing retailer with a backlog of reviews that are missing a recommendation label.

---

## Project Overview 📌

StyleSense customers keep writing useful reviews, but many skip the "would you recommend this?" question. This project trains a model on the reviews that *are* complete, then uses it to fill in the missing labels. With those labels, the business can:

- **Measure satisfaction** across the full review backlog, not just labeled reviews
- **Spot problem products early** by surfacing likely "not recommended" reviews
- **Track trends** by department, class and product

The whole workflow runs inside one pipeline: imputation, encoding, feature engineering, NLP and classification. The same object trains, tunes and scores new, raw reviews.

---

## Dataset 📊

18,442 product reviews, stored in `data/reviews.csv`. This is a cleaned version of the Women's E-Commerce Clothing Reviews dataset, provided by Udacity.

| Column | Type | Description |
|---|---|---|
| Clothing ID | Categorical | Product identifier |
| Age | Numerical | Reviewer's age |
| Title | Text | Review title |
| Review Text | Text | Review body |
| Positive Feedback Count | Numerical | Number of customers who found the review helpful |
| Division Name | Categorical | High-level product division |
| Department Name | Categorical | Product department |
| Class Name | Categorical | Product class |
| **Recommended IND** | **Target** | 1 = recommended, 0 = not recommended |

The target is imbalanced: about **82%** of reviews recommend the product.

![Target class balance](target_distribution.png)

Review length feeds one of the engineered features (a word count measured by spaces), so it is compared across the two classes.

![Review length by recommendation](review_length.png)

---

## Methodology 🛠️

### 1. Train/Test Split ✂️
An 80/20 stratified split preserves the class ratio. The test set (3,689 reviews) is held out and used only for final evaluation.

### 2. Preprocessing Pipeline 🔧
A `ColumnTransformer` sends each feature group to its own pipeline:

| Feature group | Columns | Processing |
|---|---|---|
| Numerical | Age, Positive Feedback Count | Median imputation → standard scaling |
| Categorical | Clothing ID, Division, Department, Class | Constant imputation → one-hot encoding |
| Engineered features | Review Text | Counts of spaces (length proxy), `!` and `?` → scaling |
| Review text (NLP) | Review Text | spaCy tokenization + lemmatization, lowercasing, punctuation removal → TF-IDF (unigrams + bigrams) |
| Title text (NLP) | Title | Same NLP steps with a separate TF-IDF vocabulary |

The custom transformers (`CountCharacter`, `SpacyLemmatizer`) follow the scikit-learn interface. They fill missing text with empty strings, so null values never break training or inference.

### 3. Model 🌲
A `RandomForestClassifier` runs as the last step of the pipeline, after preprocessing.

### 4. Hyperparameter Tuning 🎯
`RandomizedSearchCV` ran 3-fold cross-validation on the training data only, scored on **macro F1**. It searched:
- TF-IDF vocabulary sizes
- Number of trees
- Tree depth
- Minimum split size
- Class weighting

**Best parameters:** `class_weight="balanced"`, `n_estimators=200`, `max_depth=30`, `min_samples_split=5`, review TF-IDF `max_features=5000`, title TF-IDF `max_features=1500`
**Best cross-validated macro F1:** 0.796

---

## Results 📈

Always predicting "recommended" would already score about 82% accuracy. So the evaluation focuses on macro F1 and on recall for the minority "not recommended" class. Those are the unhappy customers StyleSense most needs to find.

| Metric (test set) | Baseline | Tuned | Change |
|---|---|---|---|
| Accuracy | 87.26% | 87.56% | +0.30 pts |
| Macro F1 | 0.72 | 0.79 | +0.07 |
| Class 0 recall (not recommended) | 0.37 | 0.65 | +0.28 |
| Class 0 F1 | 0.51 | 0.66 | +0.15 |
| Class 1 precision (recommended) | 0.87 | 0.92 | +0.05 |
| Class 1 F1 | 0.93 | 0.92 | −0.01 |

**Key finding:** Accuracy barely moved, but the tuned model catches **76% more** negative reviews (recall went from 0.37 to 0.65). Balanced class weights did most of the work. Results for the recommended class stayed essentially the same.

![Confusion matrix](confusion_matrix.png)

The top 20 features by importance show which words, phrases and engineered signals the tuned model relies on most.

![Top features](feature_importance.png)

---

## Business Implications 💡

- **Backlog labeling:** Score unlabeled reviews to estimate recommendation rates by product and department.
- **Early warning:** Send reviews the model flags as "not recommended" to merchandising or customer service.
- **Threshold choice:** Adjust the model's probability cutoff to favor recall or precision. The right choice depends on which costs more: missing an unhappy customer or a false alarm.

---

## Future Directions & Model Evolution 🔭

### Sentiment Analysis 💬
Add sentiment scores (polarity and subjectivity) as features inside the pipeline. Sentiment and recommendation often diverge in clothing reviews: a reviewer can love the color and fabric but still return an item that runs small. So the comparison is useful in its own right:

| Approach | Purpose |
|---|---|
| Sentiment score alone | Shows how far general-purpose sentiment gets on its own |
| Current pipeline | Learns retail-specific cues ("runs small," "see-through," "returned") |
| Current pipeline + sentiment | Tests whether sentiment adds signal beyond the learned vocabulary |

Comparing recall on the "not recommended" class across the three approaches would show whether general sentiment misses the reasons customers are dissatisfied.

### Advanced NLP Features 🧠
- Part-of-speech patterns (for example, adjectives describing fit and fabric)
- Named-entity recognition for brands, sizes and materials
- Aspect-based analysis linking sentiment to specific product attributes (fit, quality, comfort, price)

### Model Comparison ⚖️
- Logistic regression and linear SVM, which often do well on sparse TF-IDF features
- Gradient boosting models
- A wider hyperparameter search (more iterations and folds)

### Deployment 🚀
- Use the saved pipeline in an interactive dashboard that predicts on new reviews
- Score the unlabeled review backlog and track recommendation rates by department over time
---

## Repository Structure 📁

```
├── stylesense_recommendation_pipeline.ipynb   # Main notebook: EDA, pipeline, tuning, evaluation, inference
├── data/
│   └── reviews.csv                            # Review dataset
├── target_distribution.png                    # Class balance chart
├── review_length.png                          # Review length by class
├── confusion_matrix.png                       # Tuned-model confusion matrix
├── feature_importance.png                     # Top 20 features
├── requirements.txt                           # Python dependencies
└── README.md
```

Running the notebook also saves the trained pipeline as `stylesense_model.pkl`. That file is left out of the repo because of its size.

---

## How to Run ▶️

```bash
git clone https://github.com/mslawsky/fashion-forward-prediction-pipeline.git
cd fashion-forward-prediction-pipeline
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook stylesense_recommendation_pipeline.ipynb
```

Run all cells in order. The randomized search takes several minutes because spaCy lemmatizes the text inside each cross-validation fold.

### Using the Saved Model 💾

```python
import joblib
model = joblib.load("stylesense_model.pkl")
model.predict(new_reviews_df)  # raw columns in, predictions out
```

> The notebook defines `CountCharacter` and `SpacyLemmatizer`. Run those cells (or import them) before loading the pickle in a new session.

---

## Tools & Technologies 🧰

Python · pandas · NumPy · scikit-learn · spaCy · Matplotlib · Jupyter

---

## Contact Information 📬

- **LinkedIn:** [linkedin.com/in/melissaslawsky](https://www.linkedin.com/in/melissaslawsky)
- **Client Results:** [melissaslawsky.com/portfolio](https://melissaslawsky.com/portfolio)
- **Tableau Public:** [public.tableau.com/app/profile/melissa.slawsky1925](https://public.tableau.com/app/profile/melissa.slawsky1925/vizzes)
- **Email:** [melissa@melissaslawsky.com](mailto:melissa@melissaslawsky.com)

---

*This project was completed as part of the Udacity Data Science Nanodegree program.*

© 2026 Melissa Slawsky. All rights reserved.
