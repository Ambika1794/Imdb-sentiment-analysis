# 🎬 IMDB Movie Review Sentiment Analysis

An end-to-end NLP project that classifies IMDB movie reviews as **positive** or **negative**. Text is cleaned, converted to numeric features with **TF-IDF**, and classified by a **Logistic Regression** model. The trained model is served through an interactive **Streamlit** web app that shows the predicted sentiment along with confidence scores.

> **Live app:** _add your deployed app URL here (for example, your Streamlit Community Cloud link)_

---

## Table of Contents

- [Project Overview](#project-overview)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Repository Structure](#repository-structure)
- [App & Dashboard Details](#app--dashboard-details)
- [Setup Instructions](#setup-instructions)
- [Usage](#usage)
- [Limitations & Future Improvements](#limitations--future-improvements)

---

## Project Overview

Movie reviews are free-form text, so sentiment has to be inferred from the words people use. This project turns that into a binary classification problem:

| Label | Meaning   |
|-------|-----------|
| `1`   | Positive  |
| `0`   | Negative  |

**How it works**

1. A review is entered in the web app.
2. The text is cleaned (HTML removed, lowercased, special characters stripped).
3. A pre-fitted **TF-IDF vectorizer** converts the cleaned text into a feature vector.
4. A pre-trained **Logistic Regression** classifier predicts the sentiment and the class probabilities.
5. The app displays the label and a confidence score for both classes.

The trained model (`model.joblib`) and vectorizer (`tfidf.joblib`) are committed to the repository, so the app runs without retraining.

---

## Tech Stack

| Area | Tools |
|------|-------|
| Language | Python |
| Web app / dashboard | [Streamlit](https://streamlit.io/) |
| Machine learning | [scikit-learn](https://scikit-learn.org/) (TF-IDF vectorizer, Logistic Regression) |
| Model persistence | [joblib](https://joblib.readthedocs.io/) |
| Text cleaning | [BeautifulSoup4](https://www.crummy.com/software/BeautifulSoup/) and Python `re` |
| Dataset | IMDB movie reviews |

Dependencies are listed in [`requirements.txt`](requirements.txt): `streamlit`, `joblib`, `scikit-learn`, `beautifulsoup4`.

---

## Architecture

```mermaid
flowchart LR
    A[IMDB Reviews Dataset] --> B[Text Cleaning]
    B --> C[TF-IDF Vectorizer]
    C --> D[Logistic Regression Training]
    D --> E[(model.joblib)]
    C --> F[(tfidf.joblib)]

    subgraph APP[Streamlit App - app.py]
        direction TB
        G[User enters review] --> H[clean_text]
        H --> I[tfidf.transform]
        I --> J[model.predict and predict_proba]
        J --> K[Sentiment label and confidence bars]
    end

    E -.loaded with joblib.-> J
    F -.loaded with joblib.-> I
```

**Training stage (offline):** reviews are cleaned, vectorized with TF-IDF, and used to fit the Logistic Regression classifier. Both fitted objects are saved with `joblib`.

**Inference stage (the app):** `app.py` loads the two saved artifacts once (cached with `st.cache_resource`) and applies the same cleaning and vectorization to every new review before predicting.

> The training code is not included in this repository. Only the saved artifacts and the inference app are.

### Text cleaning pipeline

The `clean_text()` function in `app.py` applies these steps, in order:

1. Strip HTML tags with `BeautifulSoup(text, 'html.parser').get_text(" ")`
2. Convert to lowercase and trim whitespace
3. Remove every character that is not a letter, digit, or whitespace (`[^a-zA-Z0-9\s]`)

---

## Repository Structure

```
Imdb-sentiment-analysis/
├── app.py             # Streamlit application (UI + inference)
├── model.joblib       # Trained Logistic Regression model
├── tfidf.joblib       # Fitted TF-IDF vectorizer
├── requirements.txt   # Python dependencies
├── image.png          # Screenshot of the running app
└── README.md
```

---

## App & Dashboard Details

The interface is a single-page Streamlit app titled **"🎬 Movie Review Sentiment Analysis"**.

![App screenshot](image.png)

**Interface components**

| Component | Behavior |
|-----------|----------|
| Text area | Enter a movie review (placeholder: "Type something...") |
| **Predict** button | Runs cleaning, vectorization, and prediction |
| Result banner | Green banner for **Positive**, red banner for **Negative**, each showing the confidence of the predicted class (for example, `Positive Sentiment (Confidence: 83.65%)`) |
| Confidence Scores | Two progress bars showing the probability of the **Positive** and **Negative** classes |
| Empty input | A warning asks the user to enter some text before submitting |

**Implementation notes**

- `load_artifacts()` is wrapped in `@st.cache_resource`, so the model and vectorizer load once per server session rather than on every interaction.
- Probabilities come from `model.predict_proba`, where index `0` is the negative class and index `1` is the positive class.

---

## Setup Instructions

### Prerequisites

- Python 3 (a recent version supported by Streamlit and scikit-learn)
- `pip`
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Ambika1794/Imdb-sentiment-analysis.git
cd Imdb-sentiment-analysis
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

Streamlit prints a local URL (by default `http://localhost:8501`). Open it in your browser.

> **Note:** `model.joblib` and `tfidf.joblib` must stay in the same folder as `app.py`, because the app loads them by relative path. To avoid scikit-learn version warnings, use a scikit-learn version compatible with the one used to create the saved files.

---

## Usage

1. Open the app, either the live link above or your local instance.
2. Type or paste a movie review into the text box.
3. Click **Predict**.
4. Read the sentiment label and the confidence bars.

**Example**

| Input | Output |
|-------|--------|
| `good movie` | Positive Sentiment (Confidence: 83.65%) |

---

## Limitations & Future Improvements

- Bag-of-words features (TF-IDF) ignore word order, so sarcasm and negation can be misclassified.
- The classifier is binary, so neutral or mixed reviews are forced into positive or negative.
- Ideas for future work:
  - Add the training notebook or script and evaluation metrics (accuracy, precision, recall, F1) to the repository
  - Add n-gram features or compare against other models
  - Add a pinned `requirements.txt` for reproducible environments
  - Deploy the app and add the public link at the top of this README

---

## Author

[@Ambika1794](https://github.com/Ambika1794)
