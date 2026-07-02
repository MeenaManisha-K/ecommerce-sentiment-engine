import streamlit as st
import pandas as pd
from transformers import pipeline

# 1. Page Configuration
st.set_page_config(page_title="E-Commerce Sentiment Engine", layout="wide")
st.title("📊 E-Commerce Product Review Sentiment Dashboard")
st.markdown("Upload a spreadsheet of customer reviews to automatically analyze sentiment using a Deep Learning Transformer model.")

# Initialize memory (Session State) so the app doesn't reset
if "data_frame" not in st.session_state:
    st.session_state.data_frame = None

# 2. Load the ML Model (Cached so it only loads once)
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

classifier = load_model()

# 3. Sidebar Helper: Cold-Start Fix
st.sidebar.header("Testing Options")
if st.sidebar.button("💡 Load Sample Data"):
    sample_data = {
        "Review Text": [
            "The camera quality is absolutely brilliant! Highly recommend.",
            "The battery dies in 2 hours. Extremely disappointed, returning it.",
            "It arrived on time. The packaging was okay, product works as expected.",
            "Worst customer service ever. They refused to give me a refund.",
            "Amazing build quality, feels premium and fast."
        ]
    }
    st.session_state.data_frame = pd.DataFrame(sample_data)
    st.sidebar.success("Sample data loaded successfully!")

# File uploader (if they don't want sample data)
uploaded_file = st.file_uploader("Upload your file (.csv or .xlsx)", type=["csv", "xlsx"])
if uploaded_file is not None:
    if uploaded_file.name.endswith('.csv'):
        st.session_state.data_frame = pd.read_csv(uploaded_file)
    else:
        st.session_state.data_frame = pd.read_excel(uploaded_file)

# 4. Processing Pipeline
if st.session_state.data_frame is not None:
    df = st.session_state.data_frame
    columns = df.columns.tolist()
    review_col = st.selectbox("Select the column containing your reviews:", columns)
    
    if st.button("🚀 Run AI Sentiment Analysis"):
        with st.spinner("Analyzing text with DistilBERT model..."):
            
            sentiments = []
            scores = []
            
            for text in df[review_col].astype(str):
                if text.strip() == "":
                    sentiments.append("NEUTRAL")
                    scores.append(0.5)
                else:
                    result = classifier(text[:512])[0]
                    sentiments.append(result['label'])
                    scores.append(result['score'])
            
            df['Sentiment'] = sentiments
            df['Confidence Score'] = scores
            
            st.success("Analysis Complete!")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📦 Sentiment Breakdown")
                sentiment_counts = df['Sentiment'].value_counts()
                st.bar_chart(sentiment_counts)
                
            with col2:
                st.subheader("📈 Summary Metrics")
                total_reviews = len(df)
                pos_percent = (df['Sentiment'] == 'POSITIVE').sum() / total_reviews * 100
                st.metric(label="Total Reviews Processed", value=total_reviews)
                st.metric(label="Positive Sentiment Rate", value=f"{pos_percent:.1f}%")
            
            st.markdown("---")
            st.subheader("🚨 Priority Action List (Negative Reviews for Support Outreach)")
            negative_reviews = df[df['Sentiment'] == 'NEGATIVE'][[review_col, 'Confidence Score']]
            
            if not negative_reviews.empty:
                st.dataframe(negative_reviews, use_container_width=True)
            else:
                st.info("No negative reviews detected! Outstanding work.")