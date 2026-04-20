# app.py
import streamlit as st
import pandas as pd
from backend import SentimentModel
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt
from io import BytesIO
import time
import os
from PIL import Image

st.set_page_config(page_title="SentimentAI", page_icon="📊", layout="wide")

# ==================== Premium CSS ====================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');
    .stApp { background: linear-gradient(135deg, #0f172a 0%, #1e2937 100%); }
    .main-header { background: linear-gradient(90deg, #1DA1F2, #0A84FF); padding: 3.5rem 0; border-radius: 28px;
                   margin-bottom: 2.5rem; box-shadow: 0 25px 50px rgba(29, 161, 242, 0.5); position: relative; overflow: hidden; }
    .main-header::before { content: ''; position: absolute; top: -50%; left: -50%; width: 40%; height: 200%;
                           background: linear-gradient(120deg, rgba(255,255,255,0.35), transparent);
                           transform: rotate(30deg); animation: shine 7s linear infinite; }
    @keyframes shine { 0% { transform: translateX(-180%) rotate(30deg); } 100% { transform: translateX(320%) rotate(30deg); } }
    .header-title { font-family: 'Space Grotesk', sans-serif; font-size: 4rem; font-weight: 700; letter-spacing: -4px;
                    color: white; text-align: center; margin: 0; }
    .result-box { border-radius: 32px; padding: 4.5rem 2.5rem; text-align: center; background: rgba(255,255,255,0.07);
                  backdrop-filter: blur(20px); border: 2px solid; box-shadow: 0 30px 70px rgba(0,0,0,0.45); }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1 class="header-title">SentimentAI</h1>
    <p style="color:rgba(255,255,255,0.95); font-size:1.3rem; text-align:center; margin-top:15px;">
        Professional Twitter Sentiment Analysis • NLTK Naive Bayes
    </p>
</div>
""", unsafe_allow_html=True)

# ==================== Sidebar ====================
with st.sidebar:
    try:
        logo = Image.open("logo.png")
        st.image(logo, width=200)
    except:
        st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/6/6f/Logo_of_Twitter.svg/240px-Logo_of_Twitter.svg.png", width=90)
   
    st.markdown("### SentimentAI")
    st.caption("Portfolio-Ready Project")
    st.markdown("---")
   
    st.subheader("📊 Live Dataset")
    if 'data' in st.session_state:
        total = len(st.session_state.data)
        pos = len(st.session_state.data[st.session_state.data['sentiment'] == 'Positive'])
        neg = len(st.session_state.data[st.session_state.data['sentiment'] == 'Negative'])
        neu = len(st.session_state.data[st.session_state.data.get('sentiment') == 'Neutral']) if 'Neutral' in st.session_state.data['sentiment'].unique() else 0
        st.metric("Total Tweets", f"{total:,}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Positive", pos)
        c2.metric("Negative", neg)
        c3.metric("Neutral", neu)

# ==================== File Upload + Data Loading ====================
st.subheader("📁 Upload Your Own Dataset (Optional)")
uploaded_file = st.file_uploader(
    "Upload CSV file (columns: text, sentiment)",
    type=["csv"],
    help="Leave empty to use the default Sentiment.csv"
)

CSV_PATH = "Sentiment.csv"

@st.cache_data
def load_default_data():
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        return df[['text', 'sentiment']].dropna()
    else:
        st.error("❌ Default Sentiment.csv not found!")
        st.stop()

# Determine which data to use
if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)
        data = data[['text', 'sentiment']].dropna()
        st.success(f"✅ Uploaded dataset loaded! ({len(data):,} rows)", icon="📤")
        source = "uploaded"
    except Exception as e:
        st.error(f"Error reading uploaded file: {e}")
        data = load_default_data()
        source = "default"
else:
    data = load_default_data()
    source = "default"
    st.info("Using default Sentiment.csv dataset")

st.session_state.data = data

# ==================== Train Model ====================
if 'model' not in st.session_state:
    st.session_state.model = SentimentModel()

with st.spinner("🔄 Training professional Naive Bayes model..."):
    try:
        st.session_state.model.train(data)
        st.success(f"🎉 Model trained successfully on {source} dataset!", icon="✅")
    except Exception as e:
        st.error(f"Training failed: {e}")
        st.stop()

# ==================== Tabs ====================
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Real-time Analysis", "☁️ Word Clouds", "📊 Model Performance", "ℹ️ About Project"])

# ====================== TAB 1: Real-time Analysis ======================
with tab1:
    st.subheader("🔍 Real-time Sentiment Analysis")
    user_tweet = st.text_area("Enter tweet:", height=160, 
                              placeholder="I love the new update! Everything feels so smooth 🔥")
   
    if st.button("🚀 Analyze Sentiment", type="primary", width="stretch"):
        if user_tweet.strip():
            with st.spinner("Analyzing..."):
                result, confidence, top_words = st.session_state.model.predict(user_tweet)
               
                color = "#22c55e" if result == "Positive" else "#ef4444"
                emoji = "✅" if result == "Positive" else "❌"
                label = "POSITIVE" if result == "Positive" else "NEGATIVE"
               
                st.markdown(f"""
                <div class="result-box" style="border-color: {color};">
                    <h1 style="font-size: 6.5rem; margin:0; color:{color};">{confidence:.1f}%</h1>
                    <h2 style="color:{color}; margin:25px 0;">{emoji} {label} SENTIMENT</h2>
                    <p style="color:#94a3b8;">Naive Bayes Confidence</p>
                </div>
                """, unsafe_allow_html=True)
               
                st.info(f"**Tweet:** {user_tweet}")
               
                pos_prob = confidence if result == "Positive" else (100 - confidence)
                neg_prob = 100 - pos_prob
                st.progress(pos_prob/100, text=f"Positive: {pos_prob:.1f}%")
                st.progress(neg_prob/100, text=f"Negative: {neg_prob:.1f}%")
               
                st.markdown("**Top words that influenced prediction:**")
                word_str = " • ".join([f"`{w[0]}`" for w in top_words])
                st.markdown(word_str)
               
                # Optional: Save to session
                if 'user_dataset' not in st.session_state:
                    st.session_state.user_dataset = []
                if st.button("💾 Save Analysis"):
                    st.session_state.user_dataset.append({
                        "text": user_tweet, 
                        "sentiment": result,
                        "confidence": round(confidence, 1),
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                    })
                    st.success("✅ Analysis saved!", icon="💾")
        else:
            st.warning("Please enter a tweet.")

# ====================== TAB 2: Word Clouds ======================
with tab2:
    st.subheader("☁️ Word Cloud Insights")
    col1, col2 = st.columns(2)

    def generate_wordcloud(text, title, bg, cmap):
        wc = WordCloud(stopwords=STOPWORDS, background_color=bg, 
                       width=800, height=500, colormap=cmap, max_words=180).generate(text)
        fig, ax = plt.subplots(figsize=(10, 6.5))
        ax.imshow(wc)
        ax.axis('off')
        ax.set_title(title, fontsize=20)
        return fig

    pos_text = " ".join(data[data['sentiment'] == 'Positive']['text'].astype(str))
    neg_text = " ".join(data[data['sentiment'] == 'Negative']['text'].astype(str))

    with col1:
        st.pyplot(generate_wordcloud(pos_text, "Positive Words", "white", "Blues"))
    with col2:
        st.pyplot(generate_wordcloud(neg_text, "Negative Words", "#1a1a1a", "Reds"))

# ====================== TAB 3: Model Performance ======================
with tab3:
    st.subheader("📊 Advanced Model Performance")
    metrics = st.session_state.model.get_performance_metrics()
   
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
    c2.metric("F1 Score", f"{metrics['f1']*100:.1f}%")
    c3.metric("Precision", f"{metrics['precision']*100:.1f}%")
    c4.metric("Recall", f"{metrics['recall']*100:.1f}%")
   
    st.markdown("### Confusion Matrix")
    fig, ax = plt.subplots()
    ax.matshow(metrics['confusion_matrix'], cmap='Blues')
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Positive', 'Negative'])
    ax.set_yticklabels(['Positive', 'Negative'])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(metrics['confusion_matrix'][i][j]), ha='center', va='center')
    st.pyplot(fig)

# ====================== TAB 4: About ======================
with tab4:
    st.subheader("ℹ️ About This Project")
    st.markdown("""
    **Problem Statement**  
    Analyzing public sentiment from Twitter data using classical Machine Learning.

    **Tech Stack**  
    • Streamlit • NLTK Naive Bayes • Pandas • WordCloud • scikit-learn

    **Architecture**  
    Clean separation: `backend.py` (ML logic) + `app.py` (UI)

    **Future Scope**  
    - BERT/RoBERTa integration  
    - Real-time Twitter API  
    - Multi-model comparison
    """)
    st.caption("Built as a Portfolio Project • 2026")

st.caption("🚀 SentimentAI | Professional + Portfolio Ready | Upload + Premium UI Combined")