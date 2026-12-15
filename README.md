# 🕵️ Fake Review Detector | NLP & Machine Learning

<p align="center">
  **An Intelligent System for Detecting Fake and Genuine Product Reviews**
  
  Built using Natural Language Processing, TF-IDF, Logistic Regression and Streamlit.
</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Natural%20Language%20Processing-8A2BE2?style=for-the-badge)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Logistic Regression](https://img.shields.io/badge/Model-Logistic%20Regression-168C8C?style=for-the-badge)

</p>

---

## 📌 Project Overview

Online product reviews play an important role in customer purchasing decisions. However, fake, misleading, and promotional reviews can influence customer opinions and reduce trust in e-commerce platforms.

**Fake Review Detector** is a Machine Learning and Natural Language Processing (NLP) project that classifies product reviews as **FAKE or REAL** based on their textual content and behavioral characteristics.

The system combines TF-IDF text vectorization with additional linguistic and behavioral features, including sentiment scores, exclamation marks, ALL-CAPS usage, and repeated promotional phrases.

A Logistic Regression classifier learns patterns from labeled review data and generates predictions through an interactive Streamlit web application.

The application also allows users to adjust the decision threshold and observe how classification sensitivity changes.

---

## 🎯 Project Objectives

- Identify potentially fake product reviews using NLP.
- Clean and normalize unstructured review text.
- Extract meaningful textual and behavioral features.
- Combine TF-IDF with numerical features.
- Train a Logistic Regression classification model.
- Evaluate model performance using classification metrics and curves.
- Build an interactive web application for real-time review analysis.

---

## 🖥️ Application Interface

The Streamlit application provides a simple interface for analyzing product reviews.

### Fake Review Detection Dashboard

<img width="628" height="556" alt="image" src="https://github.com/user-attachments/assets/5ec79b12-d9a7-4d19-a305-c36d9ba5248a" />

**Application capabilities:**
- Paste or type a product review.
- Analyze review content.
- Adjust the prediction decision threshold.
- Get FAKE or REAL classification.
- View the predicted fake-review probability.
- Access tips for interpreting prediction results.

> Add your actual application screenshot at `screenshots/app.png`. You can also use your existing GitHub screenshot after saving it into this folder.

---

## ✨ Key Features

### 1. Text Preprocessing
- Lowercase text normalization.
- HTML tag removal.
- URL removal.
- Punctuation handling.
- Text cleaning and normalization.

### 2. Hybrid Feature Engineering

The project combines two types of features:

**A. TF-IDF Features**
- Unigram features.
- Bigram features.
- Word importance based on document frequency.
- Text representation for machine learning.

**B. Behavioral and Linguistic Features**
- Sentiment score.
- Exclamation mark count.
- ALL-CAPS detection.
- Repeated promotional phrase detection.
- Other text-based behavioral indicators.

### 3. Machine Learning Classification

- Logistic Regression classifier.
- Combined textual and numerical features.
- Interpretable classification approach.
- Probability-based predictions.

### 4. Interactive Streamlit Application

- Review text input.
- Adjustable decision threshold.
- Instant prediction results.
- Fake-review probability display.
- User-friendly interface.

### 5. Model Evaluation

- Confusion Matrix.
- ROC Curve.
- Precision-Recall Curve.
- AUC and Average Precision metrics.

---

## ⚙️ How the System Works

The project follows a complete NLP and Machine Learning workflow.

### Machine Learning Pipeline

```mermaid
flowchart TD
    A["Product Review Dataset"] --> B["Text Preprocessing"]
    B --> C["Text Cleaning and Normalization"]
    C --> D["Feature Engineering"]
    D --> E["TF-IDF Vectorization"]
    D --> F["Behavioral and Sentiment Features"]
    E --> G["Feature Combination"]
    F --> G
    G --> H["Logistic Regression"]
    H --> I["Probability Prediction"]
    I --> J["Decision Threshold"]
    J --> K["FAKE or REAL"]
    K --> L["Streamlit Web Application"]
```

### Step-by-Step Explanation

**1. Data Input**

The system accepts a labeled CSV dataset containing two columns:

- `text`: Product review content.
- `label`: Review classification label.

**2. Text Preprocessing**

Raw review text is cleaned by removing unnecessary URLs, HTML elements, punctuation and other unwanted content.

**3. Feature Extraction**

The system extracts two categories of features:

- TF-IDF features to capture important words and phrases.
- Numerical behavioral features to capture linguistic patterns.

**4. Feature Combination**

Textual and numerical features are combined into a hybrid feature representation.

**5. Model Training**

A Logistic Regression classifier is trained using the extracted features to distinguish fake reviews from genuine reviews.

**6. Prediction**

The trained pipeline generates a probability score for a new review.

**7. Threshold-Based Classification**

The probability is compared with the user-selected decision threshold to generate the final FAKE or REAL classification.

---

## 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Dataset handling |
| NumPy | Numerical computations |
| NLTK / TextBlob or configured sentiment library | Text and sentiment processing, if used |
| Scikit-learn | TF-IDF and Logistic Regression |
| TF-IDF | Text feature extraction |
| Logistic Regression | Classification algorithm |
| Matplotlib | Model evaluation visualization |
| Seaborn | Confusion matrix visualization |
| Streamlit | Interactive web application |
| Joblib | Saving and loading the trained pipeline |

---

## 📊 Model Evaluation

The project evaluates the classification model using multiple performance metrics and visualizations.

### Evaluation Visualizations

#### 1. Confusion Matrix

The confusion matrix shows the number of correctly and incorrectly classified fake and real reviews.

<img width="640" height="480" alt="image" src="https://github.com/user-attachments/assets/c12002b6-b9fe-4335-afab-70b05422b00c" />

#### 2. ROC Curve

The ROC curve evaluates the model's ability to distinguish between fake and real reviews at different classification thresholds.

<img width="640" height="480" alt="image" src="https://github.com/user-attachments/assets/50bc531f-b791-4c10-9424-06e3d3226959" />

#### 3. Precision-Recall Curve

The Precision-Recall curve illustrates the relationship between precision and recall at different thresholds.

<img width="640" height="480" alt="image" src="https://github.com/user-attachments/assets/de1e6ed5-69b3-4f52-851b-5d2920cde692" />

### Reported Evaluation

| Metric | Reported Result |
|---|---:|
| ROC-AUC | Approximately 1.00 |
| Average Precision | Approximately 1.00 |

**Important Evaluation Note:**

These reported results are obtained on balanced synthetic sample data. They should not be interpreted as evidence of equivalent performance on real-world customer reviews.

Performance should be independently validated using a representative, unseen, real-world labeled dataset.

---

## 📂 Project Structure

```text
fake-review-detector/
│
├── app/
│   └── streamlit_app.py
│
├── src/
│   ├── clean_text.py
│   ├── features.py
│   ├── train.py
│   └── predict.py
│
├── data/
│   └── reviews_sample.csv
│
├── outputs/
│   ├── pipeline.joblib
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── pr_curve.png
│
├── screenshots/
│   └── app.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

### Main Files Explained

| File | Description |
|---|---|
| `app/streamlit_app.py` | Main Streamlit application. |
| `src/clean_text.py` | Text cleaning and normalization. |
| `src/features.py` | Textual and behavioral feature extraction. |
| `src/train.py` | Model training and evaluation. |
| `src/predict.py` | Review prediction functionality. |
| `data/reviews_sample.csv` | Sample labeled review dataset. |
| `outputs/pipeline.joblib` | Saved trained ML pipeline. |
| `outputs/confusion_matrix.png` | Confusion matrix visualization. |
| `outputs/roc_curve.png` | ROC curve visualization. |
| `outputs/pr_curve.png` | Precision-Recall visualization. |

---

### Step 6: Train the Machine Learning Model

To train the model using the sample dataset:

```bash
python src/train.py --csv data/reviews_sample.csv --outdir outputs
```

This command trains the model and saves the generated pipeline and evaluation outputs in the `outputs` directory.

### Step 7: Run the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

### Step 8: Access the Application

Open the local URL provided by Streamlit, usually:

```text
http://localhost:8501
```

You can now enter product reviews and test the fake-review detection system.

---

## 🔍 Command-Line Prediction

The project also supports prediction directly through the command line.

Example:

```bash
python src/predict.py --pipeline outputs/pipeline.joblib --text "I got this for free, best product ever!!!"
```

The prediction script uses the saved pipeline to classify the supplied review.

---

## 💡 Example Review Analysis

**Example 1: Promotional-Style Review**

```text
"BEST PRODUCT EVER!!! AMAZING QUALITY!!!
BUY IT NOW!!! HIGHLY RECOMMENDED!!!"
```

**Example 2: Detailed Product Review**

```text
"The product works as expected. The build quality
is decent, although the battery life could be better.
Delivery was completed on time."
```

The application analyzes the review text and extracted features to generate a prediction.

*These examples illustrate the type of text the application can process. Actual classifications depend on the trained model.*

---

## 📈 Project Highlights

- Applied Natural Language Processing to unstructured review data.
- Implemented TF-IDF vectorization with unigram and bigram features.
- Combined text-based and numerical behavioral features.
- Built a Logistic Regression classification pipeline.
- Evaluated model performance using ROC and Precision-Recall analysis.
- Developed an interactive Streamlit prediction application.
- Implemented adjustable decision threshold functionality.

---

## 🔮 Future Improvements

- Train and validate on larger real-world review datasets.
- Experiment with advanced NLP models such as BERT.
- Implement Sentence Transformers for contextual embeddings.
- Add explainability using SHAP or LIME.
- Support multilingual review detection.
- Integrate an e-commerce review analysis API.
- Deploy the application using Streamlit Cloud or Hugging Face Spaces.

---

## ⚠️ Limitations

- The quality of predictions depends on the quality and representativeness of the training dataset.
- Synthetic sample data may not represent real-world review patterns.
- Linguistic indicators alone cannot establish whether a review is genuinely fake.
- The model should be tested on unseen, real-world reviews before practical deployment.
- Predictions should be treated as automated signals, not definitive proof of review manipulation.

---

## 👨‍💻 Author

**Anurag Deshmukh**

B.Tech – Artificial Intelligence

GitHub: [AnuragPravinDeshmukh](https://github.com/AnuragPravinDeshmukh)

---

<p align="center">

  **Built with Python, NLP and Machine Learning.**

  ⭐ If you find this project interesting, consider giving the repository a star!

</p>
