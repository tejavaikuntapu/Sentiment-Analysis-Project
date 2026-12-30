


import pandas as pd
import re
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Create screenshots folder
os.makedirs("screenshots", exist_ok=True)

# 1. Load Dataset
df = pd.read_csv("dataset/sentiment_reviews.csv")

print("Dataset Preview:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

# 2. Text Cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

df['cleaned_review'] = df['review'].apply(clean_text)

print("\nCleaned Reviews:")
print(df[['review', 'cleaned_review']].head(10))

# 3. Tokenization
df['tokens'] = df['cleaned_review'].apply(lambda text: text.split())

print("\nTokenized Reviews:")
print(df[['cleaned_review', 'tokens']].head(10))

# 4. Convert Sentiment Labels into Numbers
df['sentiment_label'] = df['sentiment'].map({
    'positive': 1,
    'negative': 0
})

print("\nNumerical Sentiment Labels:")
print(df[['sentiment', 'sentiment_label']])

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_review'],
    df['sentiment_label'],
    test_size=0.2,
    random_state=42,
    stratify=df['sentiment_label']
)

print("\nTraining Data:", len(X_train))
print("Testing Data:", len(X_test))

# 6. TF-IDF Vectorization
vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF Training Shape:", X_train_tfidf.shape)
print("TF-IDF Testing Shape:", X_test_tfidf.shape)

# 7. Train Machine Learning Model
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

print("\nModel Training Completed Successfully!")

# 8. Make Predictions
y_pred = model.predict(X_test_tfidf)

print("\nActual Sentiments:")
print(y_test.values)

print("\nPredicted Sentiments:")
print(y_pred)

# 9. Model Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm)

# 10. Sentiment Distribution Chart
plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x='sentiment',
    order=['negative', 'positive']
)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()

plt.savefig(
    "screenshots/sentiment_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 11. Confusion Matrix Heatmap
plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Negative', 'Positive'],
    yticklabels=['Negative', 'Positive']
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.tight_layout()

plt.savefig(
    "screenshots/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nBoth charts saved successfully!")
print("Check the screenshots folder.")
