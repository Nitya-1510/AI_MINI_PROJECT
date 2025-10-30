# Spam Detection Model (scikit-learn, Logistic Regression)

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report

# 1. Data Loading (you can replace with your own csv file path)
# The dataset should have columns: 'label' ('spam'/'ham'), 'message'
df = pd.read_csv("spam.csv", encoding='latin-1')[["v1", "v2"]]
df.columns = ["label", "message"]

# 2. Label Encoding
df['label_num'] = df.label.map({'ham':0, 'spam':1})

# 3. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label_num'], test_size=0.2, random_state=42)

# 4. Text Vectorization (TF-IDF)
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vect = vectorizer.fit_transform(X_train)
X_test_vect = vectorizer.transform(X_test)

# 5. Train Model (Logistic Regression)
model = LogisticRegression()
model.fit(X_train_vect, y_train)

# 6. Model Evaluation
y_pred = model.predict(X_test_vect)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# 7. Spam Prediction Function
def predict_spam(text):
    vector = vectorizer.transform([text])
    pred = model.predict(vector)
    return "SPAM" if pred[0]==1 else "NOT SPAM"

# Test with your own message
test_message = "Congratulations! You've won a free ticket to Bahamas. Click here to claim."
print("Prediction:", predict_spam(test_message))
