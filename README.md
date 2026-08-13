# Emotion Classification using NLP & Machine Learning

## 📌 Project Overview

This project focuses on **Emotion Classification from Text** using Natural Language Processing (NLP) and Machine Learning techniques.

The project preprocesses text data and converts textual information into numerical features using **Bag of Words** and **TF-IDF**. Two machine learning algorithms, **Multinomial Naive Bayes** and **Logistic Regression**, are then trained and evaluated for emotion classification.

---

## 🎯 Objective

The main objectives of this project are:

* Perform text data preprocessing
* Convert emotion labels into numerical values
* Clean and normalize textual data
* Extract features using Bag of Words
* Extract features using TF-IDF
* Train machine learning classification models
* Compare different NLP feature extraction and classification approaches
* Evaluate model performance using classification reports

---

## 📂 Dataset

The project uses an emotion text dataset containing two main columns:

| Column    | Description                           |
| --------- | ------------------------------------- |
| `text`    | Text sentence representing an emotion |
| `emotion` | Emotion associated with the text      |

The `emotion` column is converted from categorical labels into numerical values using **LabelEncoder**.

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* NLTK
* Scikit-learn
* Jupyter Notebook / Google Colab

---

## 🔄 NLP Preprocessing

The following preprocessing techniques are applied to the text:

1. Convert text to lowercase
2. Remove punctuation
3. Remove digits
4. Remove emojis
5. Remove English stop words

NLTK is used for stop-word processing.

---

## 🏷️ Label Encoding

The categorical emotion labels are converted into numerical values using Scikit-learn's `LabelEncoder`.

```python
from sklearn.preprocessing import LabelEncoder

labelencoder = LabelEncoder()
df['emotion'] = labelencoder.fit_transform(df['emotion'])
```

---

## 📊 Exploratory Data Analysis

The project performs basic dataset exploration including:

* Checking missing values
* Identifying unique emotions
* Examining emotion frequency
* Viewing the dataset after preprocessing

---

## 📝 Feature Extraction

### 1. Bag of Words

The **CountVectorizer** technique is used to represent text as a matrix of word counts.

```python
from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer()
bagofwords = vectorizer.fit_transform(df['text'])
```

Bag of Words represents each document based on the frequency of words appearing in the text.

---

### 2. TF-IDF

The project also uses **TF-IDF (Term Frequency-Inverse Document Frequency)** to represent text.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()
TF_ID = vectorizer.fit_transform(df['text'])
```

TF-IDF gives importance to words based on their frequency within documents and their occurrence across the dataset.

---

## ✂️ Train-Test Split

The processed text data is divided into training and testing datasets using:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    df['text'],
    df['emotion'],
    test_size=0.33,
    random_state=42
)
```

The dataset is split into:

* **67% Training Data**
* **33% Testing Data**

---

## 🤖 Machine Learning Models

### 1. Multinomial Naive Bayes + Bag of Words

The first model uses:

```text
Bag of Words → Multinomial Naive Bayes → Prediction
```

```python
from sklearn.naive_bayes import MultinomialNB

M_NB1 = MultinomialNB()
M_NB1.fit(x_train_bow, y_train)
```

---

### 2. Multinomial Naive Bayes + TF-IDF

The second approach combines:

```text
TF-IDF → Multinomial Naive Bayes → Prediction
```

```python
M_NB2 = MultinomialNB()
M_NB2.fit(x_train_tfidf, y_train)
```

---

### 3. Logistic Regression + Bag of Words

The third approach uses:

```text
Bag of Words → Logistic Regression → Prediction
```

```python
from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression()
lr_model.fit(x_train_bow, y_train)
```

---

### 4. Logistic Regression + TF-IDF

The final approach uses:

```text
TF-IDF → Logistic Regression → Prediction
```

```python
lr_model = LogisticRegression()
lr_model.fit(x_train_tfidf, y_train)
```

---

## 📈 Model Evaluation

Each model is evaluated using Scikit-learn's `classification_report`.

The classification report provides:

* Precision
* Recall
* F1-score
* Support

This allows comparison of the performance of different combinations of feature extraction techniques and classification algorithms.

---

## 🔬 Model Comparison

The project compares four approaches:

| Feature Extraction | Model                   |
| ------------------ | ----------------------- |
| Bag of Words       | Multinomial Naive Bayes |
| TF-IDF             | Multinomial Naive Bayes |
| Bag of Words       | Logistic Regression     |
| TF-IDF             | Logistic Regression     |

This comparison helps understand how different text representation techniques affect emotion classification performance.

---

## 📁 Project Structure

```text
Emotion-Classification-NLP-ML/
│
├── Emotion_Dataset_NLP_ML.ipynb
├── Emotiont_dataset_forNLP_Train.txt
└── README.md
```

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/Emotion-Classification-NLP-ML.git
```

### 2. Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn nltk scikit-learn
```

### 3. Open the notebook

Open:

```text
Emotion_Dataset_NLP_ML.ipynb
```

using Jupyter Notebook or Google Colab.

### 4. Run the notebook

Run the cells sequentially to perform:

```text
Data Loading
     ↓
Data Exploration
     ↓
Text Preprocessing
     ↓
Label Encoding
     ↓
Bag of Words / TF-IDF
     ↓
Train-Test Split
     ↓
Model Training
     ↓
Prediction
     ↓
Model Evaluation
```

---

## 💡 Key Learning Outcomes

Through this project, I practiced:

* Natural Language Processing
* Text preprocessing
* Label encoding
* Stop-word removal
* Punctuation and digit removal
* Emoji removal
* Bag of Words
* TF-IDF
* Multinomial Naive Bayes
* Logistic Regression
* Train-test splitting
* Classification report
* NLP-based text classification

---

## 📌 Conclusion

This project demonstrates a complete beginner-to-intermediate **NLP text classification workflow**, starting from raw text preprocessing and progressing to feature extraction and machine learning classification.

By comparing **Bag of Words vs TF-IDF** and **Multinomial Naive Bayes vs Logistic Regression**, the project provides practical experience in building and evaluating traditional machine learning models for emotion classification.

**Best Model: Logistic Regression with Bag of Words**

---

## 👨‍💻 Author

**Krish Makwana**

M.Sc. IT | Data Science / AI-ML Enthusiast

### Skills Demonstrated

`Python` `NLP` `Pandas` `NumPy` `NLTK` `Scikit-learn` `Machine Learning` `Text Classification` `Bag of Words` `TF-IDF`
