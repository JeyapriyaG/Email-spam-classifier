# Email-spam-classifier
📧 Email Spam Classifier

A machine learning project that classifies emails as Spam or Not Spam (Ham) using Natural Language Processing (NLP) and classification algorithms.

🚀 Features

Preprocessing of raw email text (tokenization, stopword removal, stemming/lemmatization).

Feature extraction using TF-IDF / Bag of Words.

Model training with popular algorithms (e.g., Naive Bayes, Logistic Regression, SVM, Random Forest).

Performance evaluation using accuracy, precision, recall, and F1-score.

Easy-to-use script for predicting whether a given email is spam.

🛠️ Tech Stack

Python 3.x

Libraries:

scikit-learn – ML algorithms & evaluation

pandas – data handling

numpy – numerical computation

nltk / spacy – text preprocessing

matplotlib / seaborn – data visualization

📂 Project Structure
📦 email-spam-classifier
 ┣ 📂 data
 ┃ ┣ spam.csv                # Dataset
 ┣ 📂 notebooks
 ┃ ┣ spam_classifier.ipynb   # Jupyter notebook for training & testing
 ┣ 📂 src
 ┃ ┣ preprocess.py           # Text preprocessing functions
 ┃ ┣ train_model.py          # Training script
 ┃ ┣ predict.py              # Predict function
 ┣ model.pkl                 # Saved trained model
 ┣ vectorizer.pkl            # Saved TF-IDF vectorizer
 ┣ requirements.txt          # Dependencies
 ┣ README.md                 # Project documentation

⚙️ Installation

Clone this repository:

git clone https://github.com/JeyapriyaG/email-spam-classifier.git
cd email-spam-classifier


Install dependencies:

pip install -r requirements.txt


(Optional) Download NLTK stopwords:

import nltk
nltk.download('stopwords')
nltk.download('punkt')

▶️ Usage
Training the Model
python src/train_model.py

Making Predictions
python src/predict.py "Congratulations! You’ve won a free iPhone, click here to claim!"


Output:

Spam

📊 Results

Accuracy: ~97%

Precision: 96%

Recall: 95%

F1-score: 95%

📌 Dataset

SMS Spam Collection Dataset (UCI ML Repository)

Or any custom email dataset in CSV format with ["label", "message"] columns.

📈 Future Improvements

Deploy model using Flask/Django for web app.

Integration with email APIs to classify incoming mails.

Use deep learning models (LSTM / BERT) for improved accuracy.

👩‍💻 Author

Developed by Jeyapriya G ✨
