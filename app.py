import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import joblib
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import re
from nltk.tokenize import TweetTokenizer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import emoji

# Page config
st.set_page_config(
    page_title="Twitter Sentiment Analyzer",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1DA1F2;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #657786;
        text-align: center;
        margin-bottom: 3rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1DA1F2;
    }
    .stButton>button {
        background-color: #1DA1F2;
        color: white;
        font-size: 1.2rem;
        padding: 0.5rem 2rem;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'preprocessor' not in st.session_state:
    st.session_state.preprocessor = None
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False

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
    # Preprocess
    processed = models['preprocessor'].preprocess(text)
    
    if model_name == 'vader':
        scores = models['vader'].polarity_scores(text)
        compound = scores['compound']
        if compound >= 0.05:
            return 'Positive', compound
        elif compound <= -0.05:
            return 'Negative', compound
        else:
            return 'Neutral', compound
    else:
        # Vectorize
        text_vec = models['vectorizer'].transform([processed])
        
        # Predict
        prediction = models[model_name].predict(text_vec)[0]
        proba = models[model_name].predict_proba(text_vec)[0]
        confidence = max(proba)
        
        return prediction, confidence

# Sidebar
st.sidebar.image("https://abs.twimg.com/icons/apple-touch-icon-192x192.png", width=100)
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", 
    [" Home", "Predict", "Model Comparison", "Dataset Insights", "About"])

# Load models
models = load_models()

if models is None:
    st.error(" Could not load models. Please ensure all model files are in the 'models/' directory.")
    st.stop()

# ==================== HOME PAGE ====================
if page == " Home":
    st.markdown("<h1 class='main-header'>Twitter Sentiment Analysis</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Analyze sentiment in tweets using Machine Learning</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### Project Goal")
        st.write("""
        Build an intelligent system to classify Twitter sentiment as:
        - 😊 **Positive**
        - 😐 **Neutral**
        - 😞 **Negative**
        """)
    
    with col2:
        st.markdown("### Dataset")
        st.write("""
        - **74,682 tweets** from Kaggle
        - Gaming & tech companies
        - 4 sentiment categories
        - Preprocessed & cleaned
        """)
    
    with col3:
        st.markdown("###  Models")
        st.write("""
        - **VADER** (Baseline)
        - **Naive Bayes**
        - **Logistic Regression**
        - **Random Forest** 
        """)
    
    st.markdown("---")
    
    # Model Performance
    st.markdown("### Model Performance")
    
    results_df = pd.DataFrame({
        'Model': ['VADER', 'Naive Bayes', 'Logistic Regression', 'Random Forest'],
        'Accuracy': [48.93, 75.73, 80.47, 91.71],
        'Training Time (s)': [0, 0.07, 2.38, 30.24]
    })
    
    fig = px.bar(results_df, x='Model', y='Accuracy', 
                 title='Model Accuracy Comparison',
                 color='Accuracy',
                 color_continuous_scale='Blues',
                 text='Accuracy')
    fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Key Features")
        st.write("""
        - Real-time sentiment prediction
        - Multiple ML models
        - Interactive visualizations
        - Batch processing
        - Model comparison
        """)
    
    with col2:
        st.markdown("### Quick Start")
        st.write("""
        1. Go to **Predict** page
        2. Enter a tweet or upload CSV
        3. Select your preferred model
        4. Get instant predictions!
        """)

# ==================== PREDICT PAGE ====================
elif page == "Predict":
    st.markdown("<h1 class='main-header'> Sentiment Prediction</h1>", unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["Single Tweet", "Batch Upload"])
    
    # Tab 1: Single Tweet
    with tab1:
        st.markdown("### Enter a Tweet")
        
        tweet_input = st.text_area(
            "Type or paste a tweet:",
            height=100,
            placeholder="Example: I absolutely love this new phone! Best purchase ever! 😍"
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            model_choice = st.selectbox(
                "Select Model:",
                ["Random Forest ", "Logistic Regression", "Naive Bayes", "VADER"]
            )
        
        with col2:
            st.write("")
            st.write("")
            predict_btn = st.button("Analyze Sentiment", use_container_width=True)
        
        if predict_btn and tweet_input:
            # Map display name to model key
            model_map = {
                "Random Forest ": "random_forest",
                "Logistic Regression": "logistic_regression",
                "Naive Bayes": "naive_bayes",
                "VADER": "vader"
            }
            
            selected_model = model_map[model_choice]
            
            with st.spinner("Analyzing..."):
                sentiment, confidence = predict_sentiment(tweet_input, models, selected_model)
                
                # Display result
                st.markdown("---")
                st.markdown("### Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if sentiment == 'Positive':
                        st.success(f"### 😊 {sentiment}")
                    elif sentiment == 'Negative':
                        st.error(f"### 😞 {sentiment}")
                    else:
                        st.info(f"### 😐 {sentiment}")
                
                with col2:
                    st.metric("Confidence", f"{confidence*100:.2f}%")
                
                with col3:
                    st.metric("Model Used", model_choice)
                
                # Show processed text
                with st.expander("View Processed Text"):
                    processed = models['preprocessor'].preprocess(tweet_input)
                    st.code(processed)
        
        elif predict_btn and not tweet_input:
            st.warning("Please enter a tweet first!")
        
        # Sample tweets
        st.markdown("---")
        st.markdown("### Examples:")
        
        examples = {
            "Positive": "I love this new iPhone! Best phone ever! 😍",
            "Negative": "Worst customer service ever. Never buying from them again 😡",
            "Neutral": "The new update is available for download now."
        }
        
        col1, col2, col3 = st.columns(3)
        
        for i, (label, example) in enumerate(examples.items()):
            with [col1, col2, col3][i]:
                st.text_area(f"{label} Example", example, height=80, key=f"example_{i}")
    
    # Tab 2: Batch Upload
    with tab2:
        st.markdown("### Upload CSV File")
        
        uploaded_file = st.file_uploader(
            "Choose a CSV file with a 'text' column",
            type=['csv']
        )
        
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            
            st.write(f"Loaded {len(df)} rows")
            st.dataframe(df.head())
            
            # Select text column
            text_col = st.selectbox("Select text column:", df.columns)
            
            model_choice = st.selectbox(
                "Select Model for batch:",
                ["Random Forest ", "Logistic Regression", "Naive Bayes", "VADER"],
                key='batch_model'
            )
            
            if st.button("Predict All"):
                model_map = {
                    "Random Forest": "random_forest",
                    "Logistic Regression": "logistic_regression",
                    "Naive Bayes": "naive_bayes",
                    "VADER": "vader"
                }
                
                selected_model = model_map[model_choice]
                
                progress_bar = st.progress(0)
                predictions = []
                confidences = []
                
                for i, text in enumerate(df[text_col]):
                    sentiment, confidence = predict_sentiment(str(text), models, selected_model)
                    predictions.append(sentiment)
                    confidences.append(confidence)
                    progress_bar.progress((i + 1) / len(df))
                
                df['Predicted_Sentiment'] = predictions
                df['Confidence'] = confidences
                
                st.success("Prediction complete!")
                
                # Show results
                st.dataframe(df)
                
                # Download
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "Download Results",
                    csv,
                    "predictions.csv",
                    "text/csv"
                )
                
                # Sentiment distribution
                fig = px.pie(df, names='Predicted_Sentiment', 
                           title='Sentiment Distribution')
                st.plotly_chart(fig)

# ==================== MODEL COMPARISON PAGE ====================
elif page == "Model Comparison":
    st.markdown("<h1 class='main-header'>Model Comparison</h1>", unsafe_allow_html=True)
    
    # Load results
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
        # Accuracy comparison
        fig = go.Figure(data=[
            go.Bar(
                x=results_df['Model'],
                y=results_df['Accuracy (%)'],
                text=results_df['Accuracy (%)'],
                texttemplate='%{text:.2f}%',
                textposition='outside',
                marker_color=['#E74C3C', '#3498DB', '#2ECC71', '#F39C12']
            )
        ])
        fig.update_layout(
            title='Model Accuracy Comparison',
            yaxis_title='Accuracy (%)',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Training time comparison
        fig = go.Figure(data=[
            go.Bar(
                x=results_df['Model'],
                y=results_df['Training Time (s)'],
                text=results_df['Training Time (s)'],
                texttemplate='%{text:.2f}s',
                textposition='outside',
                marker_color=['#95A5A6', '#3498DB', '#2ECC71', '#F39C12']
            )
        ])
        fig.update_layout(
            title='Training Time Comparison',
            yaxis_title='Time (seconds)',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Performance metrics radar
    st.markdown("### Performance Metrics Radar")
    
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    fig = go.Figure()
    
    for model in results_df['Model']:
        row = results_df[results_df['Model'] == model].iloc[0]
        fig.add_trace(go.Scatterpolar(
            r=[row['Accuracy (%)'], row['Precision']*100, 
               row['Recall']*100, row['F1-Score']*100],
            theta=categories,
            fill='toself',
            name=model
        ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)

# ==================== DATASET INSIGHTS PAGE ====================
elif page == "Dataset Insights":
    st.markdown("<h1 class='main-header'> Dataset Insights</h1>", unsafe_allow_html=True)
    
    # Load dataset
    try:
        df = pd.read_csv('data/tweets_preprocessed.csv')
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Tweets", f"{len(df):,}")
        
        with col2:
            st.metric("Unique Entities", df['entity'].nunique())
        
        with col3:
            avg_length = df['text_length'].mean()
            st.metric("Avg Tweet Length", f"{avg_length:.0f} chars")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Sentiment distribution
            sentiment_counts = df['sentiment'].value_counts()
            fig = px.pie(values=sentiment_counts.values, 
                        names=sentiment_counts.index,
                        title='Sentiment Distribution',
                        color_discrete_sequence=['#E74C3C', '#2ECC71', '#95A5A6', '#3498DB'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Top entities
            top_entities = df['entity'].value_counts().head(10)
            fig = px.bar(x=top_entities.values, y=top_entities.index,
                        orientation='h',
                        title='Top 10 Entities',
                        labels={'x': 'Tweet Count', 'y': 'Entity'})
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Text length distribution
        st.markdown("### Tweet Length Distribution")
        fig = px.histogram(df, x='text_length', nbins=50,
                          title='Distribution of Tweet Lengths')
        fig.update_layout(xaxis_title='Characters', yaxis_title='Frequency')
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Word cloud
        st.markdown("### Word Cloud")
        
        sentiment_filter = st.selectbox("Select sentiment:", 
                                       ['All'] + list(df['sentiment'].unique()))
        
        if sentiment_filter == 'All':
            text_data = ' '.join(df['processed_text'].dropna())
        else:
            text_data = ' '.join(df[df['sentiment'] == sentiment_filter]['processed_text'].dropna())
        
        if len(text_data) > 0:
            wordcloud = WordCloud(width=800, height=400, 
                                background_color='white',
                                colormap='viridis').generate(text_data)
            
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig)
        
    except FileNotFoundError:
        st.error("Dataset not found. Please ensure 'data/tweets_preprocessed.csv' exists.")

# ==================== ABOUT PAGE ====================
elif page == "About":
    st.markdown("<h1 class='main-header'> About This Project</h1>", unsafe_allow_html=True)
    
    st.markdown("""
    ### Project Overview
    
    This project implements a comprehensive **Twitter Sentiment Analysis System** using multiple 
    machine learning approaches to classify tweet sentiment.
    
    ### Methodology
    
    #### 1. Data Collection
    - **Source**: Kaggle Twitter Entity Sentiment Analysis Dataset
    - **Size**: 74,682 tweets
    - **Labels**: Positive, Negative, Neutral, Irrelevant
    
    #### 2. Preprocessing
    - URL removal
    - Mention (@) removal
    - Emoji conversion to text
    - Tokenization
    - Stop word removal (keeping sentiment words)
    - Lemmatization
    
    #### 3. Feature Extraction
    - **TF-IDF Vectorization**
    - Vocabulary: 10,000 most common terms
    - N-grams: Unigrams and Bigrams
    
    #### 4. Models Implemented
    
    **VADER (Baseline)**
    - Rule-based sentiment analyzer
    - Fast, no training required
    - Accuracy: 48.93%
    
    **Naive Bayes**
    - Probabilistic classifier
    - Training time: 0.07 seconds
    - Accuracy: 75.73%
    
    **Logistic Regression**
    - Linear classification model
    - Training time: 2.38 seconds
    - Accuracy: 80.47%
    
    **Random Forest** 
    - Ensemble of 100 decision trees
    - Training time: 30.24 seconds
    - **Accuracy: 91.71%** 
    
    ### Key Results
    
    - **Best Performance**: Random Forest (91.71%)
    - **Improvement over baseline**: +42.78%
    - **Balanced performance** across all sentiment classes
    
    ### Technologies Used
    
    - **Python**: Core programming language
    - **Scikit-learn**: Machine learning models
    - **NLTK**: Natural language processing
    - **Streamlit**: Web dashboard
    - **Plotly**: Interactive visualizations
    - **Pandas**: Data manipulation
    
    ### Developer
    
    **Deekshita**  
    Final Year Computer Science Project  
    University of Leicester  
    
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #657786;'>
    <p> Twitter Sentiment Analysis </p>
</div>
""", unsafe_allow_html=True)