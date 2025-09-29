import pandas as pd
import nltk
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 🎯 Style settings
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (7, 5)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12

# Download NLTK stopwords if not present
nltk.download("stopwords")

# 📥 Load dataset
try:
    df = pd.read_csv("data/spam.csv")
except FileNotFoundError:
    print("⚠️ Dataset not found! Please download it first.")
    exit()

# 🎯 Features and labels
X = df["message"]
y = df["label"]

# 🔀 Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 📝 Text vectorization
cv = CountVectorizer(stop_words="english")
X_train_cv = cv.fit_transform(X_train)
X_test_cv = cv.transform(X_test)

# 🤖 Define models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Support Vector Machine": LinearSVC()
}

results = {}

# 🚀 Train & evaluate each model
for name, model in models.items():
    print(f"\n🔹 Training {name}...")
    model.fit(X_train_cv, y_train)
    y_pred = model.predict(X_test_cv)
    
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    
    print(f"✅ {name} Accuracy: {acc:.4f}")
    print("📊 Classification Report:\n", classification_report(y_test, y_pred))
    
    # 🎨 Plot confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

# 🏆 Pick the best model
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print("\n🏆 Best Model:", best_model_name, "with Accuracy:", results[best_model_name])

# 💾 Save best model & vectorizer
joblib.dump(best_model, "spam_classifier_model.pkl")
joblib.dump(cv, "vectorizer.pkl")
print("\n✅ Best model saved as spam_classifier_model.pkl")

# 📊 Final comparison chart
plt.figure(figsize=(7, 5))
sns.barplot(x=list(results.keys()), y=list(results.values()), palette="viridis")
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.title("Model Comparison - Spam Classifier")
for i, v in enumerate(results.values()):
    plt.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")
plt.show()
