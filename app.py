import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("spam_classifier_model.pkl")
cv = joblib.load("vectorizer.pkl")

# 🎯 Page Config
st.set_page_config(
    page_title="📧 Spam Classifier",
    page_icon="📩",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 🌈 Custom CSS
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #f4f6f9, #eaf0f7);
    }

    /* Title */
    .main-title {
        text-align: center;
        color: #2c3e50;
        font-size: 48px !important;
        font-weight: bold;
        margin-bottom: 5px;
    }

    /* Subtitle */
    .subtitle {
        text-align: center;
        font-size: 20px;
        color: #555;
        margin-bottom: 30px;
    }

    /* Input box */
    .stTextArea textarea {
        font-size: 16px !important;
        border-radius: 12px;
        border: 1px solid #ccc;
        padding: 12px;
    }

    /* Prediction result box */
    .result-box {
        padding: 25px;
        border-radius: 15px;
        font-size: 22px;
        font-weight: bold;
        text-align: center;
        margin-top: 25px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.15);
    }
    .spam {
        background: linear-gradient(135deg, #ff6b6b, #ff4d4d);
        color: white;
    }
    .ham {
        background: linear-gradient(135deg, #2ecc71, #27ae60);
        color: white;
    }

    /* Predict button */
    div.stButton > button {
        width: 100%;
        border-radius: 12px;
        background: linear-gradient(90deg, #3498db, #2980b9);
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 10px;
        transition: 0.3s;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #2980b9, #1f6391);
        transform: scale(1.02);
    }

    /* Footer */
    .footer {
        text-align: center;
        color: grey;
        font-size: 14px;
        margin-top: 40px;
    }
    </style>
""", unsafe_allow_html=True)

# 🚀 Title
st.markdown("<div class='main-title'>📧 Spam Message Classifier</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Classify SMS or Emails as <b>Spam</b> or <b>Ham</b> instantly 🚀</div>", unsafe_allow_html=True)

# 📝 Input (center alignment with columns)
col1, col2, col3 = st.columns([1, 2, 1])  
with col2:
    user_input = st.text_area("✍️ Enter your message:", height=150, placeholder="e.g. Congratulations! You’ve won a $500 gift card 🎁")

    # 🔍 Prediction
    if st.button("🔮 Predict"):
        if user_input.strip() == "":
            st.warning("⚠️ Please enter a message first.")
        else:
            input_data = cv.transform([user_input])
            prediction = model.predict(input_data)[0]
            proba = model.predict_proba(input_data)[0]

            if prediction == "spam":
                st.markdown(f"<div class='result-box spam'>🚨 <br> <b>SPAM detected!</b><br> Confidence: {proba[1]*100:.2f}%</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='result-box ham'>✅ <br> <b>HAM (Not Spam)</b><br> Confidence: {proba[0]*100:.2f}%</div>", unsafe_allow_html=True)

# 🌟 Sidebar
st.sidebar.title("📊 About Project")
st.sidebar.info(
    "This project uses **Machine Learning** to classify messages as **Spam** or **Ham (Not Spam)**. "
    "It is trained on the **SMS Spam Collection Dataset**."
)

st.sidebar.markdown("### 🔗 Dataset")
st.sidebar.write("[SMS Spam Collection Dataset](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection)")

st.sidebar.markdown("### ⚙️ Model Used")
st.sidebar.write("- CountVectorizer (Bag of Words)\n- Naive Bayes Classifier")

st.sidebar.markdown("### 📈 Accuracy")
st.sidebar.success("Approx. 96% on test data ✅")

st.sidebar.markdown("---")
st.sidebar.markdown("👩‍💻 Built with **Streamlit & Scikit-learn**")

# ℹ️ Footer
st.markdown(
    "<div class='footer'>👨‍💻 Built with <b>Streamlit</b> | 🔬 Trained using <b>Scikit-learn</b><br>"
    "📊 Dataset: SMS Spam Collection | Accuracy: ~96%</div>",
    unsafe_allow_html=True
)
