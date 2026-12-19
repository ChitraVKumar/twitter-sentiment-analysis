"""
Twitter Sentiment Analysis Dashboard - Clean Version
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
from nltk.tokenize import TweetTokenizer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import emoji
import os

# Page config
st.set_page_config(
    page_title="Twitter Sentiment Analyzer",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stButton>button {
        background-color: #1DA1F2;
        color: white;
        font-size: 1.1rem;
        padding: 0.5rem 2rem;
        border-radius: 10px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #0d8bd9;
    }
</style>
""", unsafe_allow_html=True)

# Preprocessing class
class TweetPreprocessor:
    """Preprocesses tweets"""
    def __init__(self):
        self.tokenizer = TweetTokenizer(preserve_case=False, reduce_len=True)
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        keep_words = {'not', 'no', 'nor', 'but', 'however', 'yet', 'very', 'too'}
        self.stop_words = self.stop_words - keep_words
    
    def preprocess(self, text):
        if pd.isna(text) or text == '':
            return ''
        
        text = str(text).lower()
        text = emoji.demojize(text, delimiters=(" ", " "))
        text = re.sub(r'http\S+|www\.\S+', '', text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#(\w+)', r'\1', text)
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        tokens = self.tokenizer.tokenize(text)
        tokens = [t for t in tokens if t not in self.stop_words]
        tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        tokens = [t for t in tokens if len(t) > 2 and not t.isdigit()]
        
        return ' '.join(tokens)

# Load models
@st.cache_resource
def load_models():
    """Load all trained models"""
    try:
        models_exist = all([
            os.path.exists('models/tfidf_vectorizer.pkl'),
            os.path.exists('models/logistic_regression.pkl'),
            os.path.exists('models/naive_bayes.pkl'),
            os.path.exists('models/random_forest.pkl')
        ])
        
        if not models_exist:
            return None
        
        vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        lr_model = joblib.load('models/logistic_regression.pkl')
        nb_model = joblib.load('models/naive_bayes.pkl')
        rf_model = joblib.load('models/random_forest.pkl')
        vader = SentimentIntensityAnalyzer()
        preprocessor = TweetPreprocessor()
        
        return {
            'vectorizer': vectorizer,
            'logistic_regression': lr_model,
            'naive_bayes': nb_model,
            'random_forest': rf_model,
            'vader': vader,
            'preprocessor': preprocessor
        }
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None

# Predict sentiment
def predict_sentiment(text, models, model_name='random_forest'):
    """Predict sentiment for a tweet"""
    try:
        processed = models['preprocessor'].preprocess(text)
        
        if model_name == 'vader':
            scores = models['vader'].polarity_scores(text)
            compound = scores['compound']
            if compound >= 0.05:
                return 'Positive', abs(compound)
            elif compound <= -0.05:
                return 'Negative', abs(compound)
            else:
                return 'Neutral', abs(compound)
        else:
            if not processed:
                return 'Neutral', 0.5
            
            text_vec = models['vectorizer'].transform([processed])
            prediction = models[model_name].predict(text_vec)[0]
            proba = models[model_name].predict_proba(text_vec)[0]
            confidence = max(proba)
            
            return prediction, confidence
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return 'Error', 0.0

# Sidebar
st.sidebar.image("https://abs.twimg.com/icons/apple-touch-icon-192x192.png", width=80)
st.sidebar.title("📱 Navigation")
page = st.sidebar.radio("", 
    ["🏠 Home", "🔮 Predict", "📊 Model Comparison", "📈 Dataset Insights", "ℹ️ About"],
    label_visibility="collapsed")

# Load models
with st.spinner("Loading models..."):
    models = load_models()

if models is None:
    st.error("⚠️ Could not load models. Please ensure all model files are in the 'models/' directory.")
    st.info("Expected files:\n- models/tfidf_vectorizer.pkl\n- models/logistic_regression.pkl\n- models/naive_bayes.pkl\n- models/random_forest.pkl")
    st.stop()

# ==================== HOME PAGE ====================
if page == "🏠 Home":
    st.markdown("""
    <div style='text-align: center; padding: 2rem 0;'>
        <h1 style='font-size: 3.5rem; color: #1DA1F2;'>😊 Twitter Sentiment Analysis</h1>
        <p style='font-size: 1.5rem; color: #657786;'>Powered by Advanced Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 2rem; border-radius: 15px; text-align: center; color: white;'>
            <h1 style='font-size: 2.5rem; margin: 0;'>91.71%</h1>
            <p style='margin-top: 0.5rem;'>Best Accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                    padding: 2rem; border-radius: 15px; text-align: center; color: white;'>
            <h1 style='font-size: 2.5rem; margin: 0;'>74K+</h1>
            <p style='margin-top: 0.5rem;'>Tweets</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); 
                    padding: 2rem; border-radius: 15px; text-align: center; color: white;'>
            <h1 style='font-size: 2.5rem; margin: 0;'>4</h1>
            <p style='margin-top: 0.5rem;'>ML Models</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); 
                    padding: 2rem; border-radius: 15px; text-align: center; color: white;'>
            <h1 style='font-size: 2.5rem; margin: 0;'>+43%</h1>
            <p style='margin-top: 0.5rem;'>Improvement</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Model comparison chart
    results_df = pd.DataFrame({
        'Model': ['VADER', 'Naive Bayes', 'Logistic Regression', 'Random Forest'],
        'Accuracy': [48.93, 75.73, 80.47, 91.71]
    })
    
    fig = px.bar(results_df, x='Model', y='Accuracy',
                 title='Model Performance Comparison',
                 color='Accuracy',
                 color_continuous_scale='Blues')
    fig.update_traces(text=results_df['Accuracy'], texttemplate='%{text:.2f}%', textposition='outside')
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# ==================== PREDICT PAGE ====================
elif page == "🔮 Predict":
    st.title("🔮 Sentiment Prediction")
    st.write("Analyze tweet sentiment in real-time using our trained ML models")
    
    st.markdown("---")
    
    # Model selection
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown("### 💬 Enter Your Tweet")
    
    with col2:
        model_choice = st.selectbox(
            "Model:",
            ["Random Forest ⭐", "Logistic Regression", "Naive Bayes", "VADER"]
        )
    
    # Tweet input
    tweet_input = st.text_area(
        "",
        height=120,
        placeholder="Example: I absolutely love this new phone! Best purchase ever! 😍",
        key="tweet_input"
    )
    
    # Analyze button
    if st.button("🔮 Analyze Sentiment", use_container_width=True):
        if tweet_input and tweet_input.strip():
            model_map = {
                "Random Forest ⭐": "random_forest",
                "Logistic Regression": "logistic_regression",
                "Naive Bayes": "naive_bayes",
                "VADER": "vader"
            }
            
            selected_model = model_map[model_choice]
            
            with st.spinner("Analyzing..."):
                sentiment, confidence = predict_sentiment(tweet_input, models, selected_model)
                
                st.markdown("---")
                st.markdown("### 📊 Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if sentiment == 'Positive':
                        st.success("### 😊 Positive")
                    elif sentiment == 'Negative':
                        st.error("### 😞 Negative")
                    else:
                        st.info("### 😐 Neutral")
                
                with col2:
                    st.metric("Confidence", f"{confidence*100:.1f}%")
                
                with col3:
                    st.metric("Model", model_choice)
                
                # Processed text
                with st.expander("🔍 View Details"):
                    processed = models['preprocessor'].preprocess(tweet_input)
                    st.write("**Original:**")
                    st.info(tweet_input)
                    st.write("**Processed:**")
                    st.code(processed if processed else "[Empty after preprocessing]")
        else:
            st.warning("⚠️ Please enter a tweet first!")
    
    # Examples
    st.markdown("---")
    st.markdown("### 💡 Example Tweets")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write("**😊 Positive**")
        if st.button("I love this! 😍", use_container_width=True):
            st.info("Click 'Analyze Sentiment' after typing this in the box above")
    
    with col2:
        st.write("**😞 Negative**")
        if st.button("Worst experience ever 😡", use_container_width=True):
            st.info("Click 'Analyze Sentiment' after typing this in the box above")
    
    with col3:
        st.write("**😐 Neutral**")
        if st.button("Update available now", use_container_width=True):
            st.info("Click 'Analyze Sentiment' after typing this in the box above")

# ==================== MODEL COMPARISON PAGE ====================
elif page == "📊 Model Comparison":
    st.title("📊 Model Performance Comparison")
    
    results_df = pd.DataFrame({
        'Model': ['VADER', 'Naive Bayes', 'Logistic Regression', 'Random Forest'],
        'Accuracy (%)': [48.93, 75.73, 80.47, 91.71],
        'Precision': [0.47, 0.76, 0.80, 0.92],
        'Recall': [0.49, 0.75, 0.80, 0.92],
        'F1-Score': [0.46, 0.75, 0.80, 0.92],
        'Training Time (s)': [0, 0.07, 2.38, 30.24]
    })
    
    st.dataframe(results_df, use_container_width=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(results_df, x='Model', y='Accuracy (%)',
                    title='Accuracy Comparison',
                    color='Accuracy (%)',
                    color_continuous_scale='Greens')
        fig.update_traces(text=results_df['Accuracy (%)'], 
                         texttemplate='%{text:.2f}%', 
                         textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.bar(results_df, x='Model', y='Training Time (s)',
                    title='Training Time Comparison',
                    color='Training Time (s)',
                    color_continuous_scale='Reds')
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Radar chart
    st.markdown("### 📈 Performance Metrics Radar")
    
    fig = go.Figure()
    
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    for idx, row in results_df.iterrows():
        fig.add_trace(go.Scatterpolar(
            r=[row['Accuracy (%)'], row['Precision']*100, 
               row['Recall']*100, row['F1-Score']*100],
            theta=categories,
            fill='toself',
            name=row['Model']
        ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)

# ==================== DATASET INSIGHTS PAGE ====================
elif page == "📈 Dataset Insights":
    st.title("📈 Dataset Analysis")
    
    try:
        df = pd.read_csv('data/tweets_preprocessed.csv')
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Tweets", f"{len(df):,}")
        with col2:
            st.metric("Unique Entities", df['entity'].nunique())
        with col3:
            st.metric("Avg Length", f"{df['text_length'].mean():.0f} chars")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            sentiment_counts = df['sentiment'].value_counts()
            fig = px.pie(values=sentiment_counts.values, 
                        names=sentiment_counts.index,
                        title='Sentiment Distribution')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            top_entities = df['entity'].value_counts().head(10)
            fig = px.bar(x=top_entities.values, y=top_entities.index,
                        orientation='h',
                        title='Top 10 Entities')
            st.plotly_chart(fig, use_container_width=True)
        
    except FileNotFoundError:
        st.error("⚠️ Dataset not found at 'data/tweets_preprocessed.csv'")

# ==================== ABOUT PAGE ====================
elif page == "ℹ️ About":
    st.title("ℹ️ About This Project")
    
    st.markdown("""
    ### 🎓 Twitter Sentiment Analysis
    
    This project implements a comprehensive sentiment analysis system using multiple machine learning approaches.
    
    #### 📊 Dataset
    - **Source:** Kaggle Twitter Entity Sentiment Analysis
    - **Size:** 74,682 tweets
    - **Categories:** Positive, Negative, Neutral, Irrelevant
    
    #### 🤖 Models
    - **VADER:** Rule-based baseline (48.93%)
    - **Naive Bayes:** Probabilistic classifier (75.73%)
    - **Logistic Regression:** Linear model (80.47%)
    - **Random Forest:** Ensemble method (91.71%) ⭐
    
    #### 🛠️ Technologies
    - Python 3.x
    - Scikit-learn
    - NLTK
    - Streamlit
    - Plotly
    
    #### 📈 Key Achievement
    Achieved **91.71% accuracy** with Random Forest, representing a **+42.78%** improvement over the VADER baseline.
    
    ---
    
    **Developed by:** Chitra  
    **University:** University of Leicester  
    **Year:** 2026
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #657786;'>
    <p>Made with ❤️ using Streamlit | © 2026 Twitter Sentiment Analysis</p>
</div>
""", unsafe_allow_html=True)