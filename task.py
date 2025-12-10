
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load Dataset
print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

try:
    file_path = 'SMSSpamCollection'
    df = pd.read_csv(file_path, sep='\t', names=['label', 'message'], encoding='utf-8')
    print(f"SUCCESS! Loaded {len(df)} real messages from dataset!")
    print("=" * 60)
except Exception as e:
    print(f"Error: {e}")
    print("Using sample data...")
    data = {
        'label': ['ham', 'spam', 'ham', 'spam', 'ham', 'spam'],
        'message': [
            'Hey, how are you doing today?',
            'WINNER!! You have won a $1000 prize! Call now!',
            'Can we meet tomorrow for coffee?',
            'Congratulations! Click here to claim your FREE iPhone',
            'Thanks for your help yesterday',
            'URGENT! Your account will be closed. Verify now!'
        ]
    }
    df = pd.DataFrame(data)

# Data Overview
print("\nData Overview:")
print("-" * 60)
print(df.head(10))
print(f"\nTotal Messages: {len(df)}")
print(f"\nClass Distribution:")
print(df['label'].value_counts())

# Convert labels to numbers
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# Split data
X = df['message']
y = df['label_num']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nData Split:")
print(f"   Training: {len(X_train)} messages")
print(f"   Testing: {len(X_test)} messages")

# Vectorization
vectorizer = TfidfVectorizer(max_features=3000, stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print(f"\nText Vectorization:")
print(f"   Features extracted: {X_train_vec.shape[1]}")

# Train Model
print("\n" + "=" * 60)
print("Training Naive Bayes Model...")
print("=" * 60)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Predictions
y_pred = model.predict(X_test_vec)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print("-" * 60)
print(classification_report(y_test, y_pred, 
                          target_names=['Ham (Normal)', 'Spam (Junk)']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Test on new messages
print("\n" + "=" * 60)
print("Testing on New Messages:")
print("=" * 60)

test_messages = [
    "Hey friend, want to grab lunch?",
    "CONGRATULATIONS! You won $10,000! Click here NOW!",
    "Can you send me the report?",
    "FREE MONEY! Limited time offer!"
]

test_vec = vectorizer.transform(test_messages)
predictions = model.predict(test_vec)

for msg, pred in zip(test_messages, predictions):
    label = "SPAM" if pred == 1 else "HAM"
    print(f"\n[{label}] {msg}")

print("\n" + "=" * 60)
print("Model training complete!")
print("=" * 60)
