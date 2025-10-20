"""
Streamlit Web Application for Mental Health Prediction System
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from pathlib import Path
import sys

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from infer import MentalHealthPredictor
from config import MODEL_PATH, LABEL_MAPPING_PATH


# Page configuration
st.set_page_config(
    page_title="Mental Health Prediction System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .prediction-card {
        background-color: #e8f4fd;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 2px solid #1f77b4;
        text-align: center;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .maroon-text {
        color: #800000;
        font-weight: bold;
    }
    .maroon-text-light {
        color: #A0522D;
        font-weight: normal;
    }
    .maroon-text-dark {
        color: #5D0000;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False


@st.cache_resource
def load_model():
    """Load the trained model and return predictor instance"""
    try:
        predictor = MentalHealthPredictor()
        predictor.load_model()
        return predictor
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None


def main():
    """Main application function"""
    
    # Header
    st.markdown('<h1 class="main-header">🧠 Mental Health Prediction System</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("📊 Model Information")
        
        # Load model button
        if st.button("🔄 Load Model", type="primary"):
            with st.spinner("Loading model..."):
                st.session_state.predictor = load_model()
                if st.session_state.predictor:
                    st.session_state.model_loaded = True
                    st.success("Model loaded successfully!")
                else:
                    st.session_state.model_loaded = False
        
        # Model info
        if st.session_state.model_loaded and st.session_state.predictor:
            info = st.session_state.predictor.get_model_info()
            
            st.subheader("Model Details")
            st.write(f"**Type:** {info['model_type']}")
            st.write(f"**Classes:** {info['n_classes']}")
            st.write(f"**Features:** {len(info['features'])}")
            
            # Important note with maroon text
            st.markdown("""
            <div style="margin: 1rem 0;">
                <p class="maroon-text-dark">📌 Model Status: Ready for Prediction</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Feature importance
            st.subheader("Feature Importance")
            try:
                importance_df = st.session_state.predictor.get_feature_importance()
                
                if not importance_df.empty:
                    fig_importance = px.bar(
                        importance_df.head(10),
                        x='importance',
                        y='feature',
                        orientation='h',
                        title="Top 10 Feature Importance",
                        color='importance',
                        color_continuous_scale='Blues'
                    )
                    fig_importance.update_layout(height=400)
                    st.plotly_chart(fig_importance, use_container_width=True)
                else:
                    st.warning("Feature importance data is empty")
            except Exception as e:
                st.error(f"Error loading feature importance: {str(e)}")
                st.info("This might be due to model preprocessing differences. The model is still functional for predictions.")
    
    # Main content
    if not st.session_state.model_loaded:
        st.warning("⚠️ Please load the model first using the button in the sidebar.")
        
        # Show instructions
        st.markdown("""
        ## 📋 Instructions
        
        1. **Load Model**: Click the "Load Model" button in the sidebar
        2. **Input Data**: Fill in the form below with the required information
        3. **Get Prediction**: Click "Predict Mental Health Status" to get results
        4. **View Results**: See the prediction, confidence, and probability distribution
        
        <div style="margin: 1rem 0;">
            <p class="maroon-text">⚠️ Important: Please ensure all fields are filled correctly for accurate predictions.</p>
        </div>
        
        ## 🔍 Features Used
        
        The model uses the following features to make predictions:
        - **Age**: Age of the person
        - **Daily Screen Time**: Hours spent on screen per day
        - **Sleep Quality**: Sleep quality score (1-10)
        - **Stress Level**: Stress level score (1-10)
        - **Days Without Social Media**: Days without social media
        - **Exercise Frequency**: Exercise frequency per week
        - **Happiness Index**: Happiness index score (1-10)
        - **Gender**: Gender (Male/Female/Other)
        - **Social Media Platform**: Primary social media platform
        """, unsafe_allow_html=True)
        
        return
    
    # Input form
    st.header("📝 Input Form")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input(
            "Age",
            min_value=10,
            max_value=100,
            value=25,
            help="Age of the person"
        )
        
        daily_screen_time = st.number_input(
            "Daily Screen Time (hours)",
            min_value=0.0,
            max_value=24.0,
            value=5.0,
            step=0.5,
            help="Hours spent on screen per day"
        )
        
        sleep_quality = st.slider(
            "Sleep Quality (1-10)",
            min_value=1,
            max_value=10,
            value=7,
            help="Sleep quality score (1 = Poor, 10 = Excellent)"
        )
        
        stress_level = st.slider(
            "Stress Level (1-10)",
            min_value=1,
            max_value=10,
            value=5,
            help="Stress level score (1 = Low, 10 = High)"
        )
    
    with col2:
        days_without_social_media = st.number_input(
            "Days Without Social Media",
            min_value=0.0,
            max_value=30.0,
            value=2.0,
            step=0.5,
            help="Days without social media"
        )
        
        exercise_frequency = st.number_input(
            "Exercise Frequency (per week)",
            min_value=0.0,
            max_value=7.0,
            value=3.0,
            step=0.5,
            help="Exercise frequency per week"
        )
        
        happiness_index = st.slider(
            "Happiness Index (1-10)",
            min_value=1,
            max_value=10,
            value=7,
            help="Happiness index score (1 = Low, 10 = High)"
        )
        
        gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Other"],
            help="Gender"
        )
        
        social_media_platform = st.selectbox(
            "Social Media Platform",
            ["Facebook", "Instagram", "TikTok", "YouTube", "X (Twitter)", "LinkedIn"],
            help="Primary social media platform"
        )
    
    # Prediction button
    if st.button("🔮 Predict Mental Health Status", type="primary", use_container_width=True):
        with st.spinner("Making prediction..."):
            try:
                # Make prediction
                result = st.session_state.predictor.predict_single(
                    age=age,
                    daily_screen_time=daily_screen_time,
                    sleep_quality=sleep_quality,
                    stress_level=stress_level,
                    days_without_social_media=days_without_social_media,
                    exercise_frequency=exercise_frequency,
                    happiness_index=happiness_index,
                    gender=gender,
                    social_media_platform=social_media_platform
                )
                
                # Display results
                st.header("🎯 Prediction Results")
                
                # Important note with maroon text
                st.markdown("""
                <div style="margin: 1rem 0;">
                    <p class="maroon-text-dark">📊 Analysis Complete - Results Below</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Main prediction card
                col1, col2, col3 = st.columns([1, 2, 1])
                
                with col2:
                    st.markdown(f"""
                    <div class="prediction-card">
                        <h2>Predicted Status: {result['prediction']}</h2>
                        <h3>Confidence: {result['confidence']:.1%}</h3>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Metrics
                st.subheader("📊 Detailed Metrics")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Confidence", f"{result['confidence']:.1%}")
                
                with col2:
                    st.metric("Prediction", result['prediction'])
                
                with col3:
                    st.metric("Numeric Value", result['prediction_numeric'])
                
                # Probability distribution
                st.subheader("📈 Probability Distribution")
                
                # Create probability chart
                prob_df = pd.DataFrame([
                    {"Class": class_name, "Probability": prob}
                    for class_name, prob in result['probabilities'].items()
                ])
                
                fig_prob = px.bar(
                    prob_df,
                    x="Class",
                    y="Probability",
                    title="Prediction Probabilities",
                    color="Probability",
                    color_continuous_scale="RdYlBu_r"
                )
                fig_prob.update_layout(
                    yaxis_tickformat='.1%',
                    height=400
                )
                st.plotly_chart(fig_prob, use_container_width=True)
                
                # Input data summary
                st.subheader("📋 Input Summary")
                
                input_df = pd.DataFrame([result['input_data']])
                st.dataframe(input_df, use_container_width=True)
                
                # Interpretation
                st.subheader("💡 Interpretation")
                
                interpretation = get_interpretation(result)
                st.markdown(interpretation)
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
    
    # Additional information
    st.markdown("---")
    
    # Warning disclaimer
    st.markdown("""
    <div class="warning-box">
        <h4 class="maroon-text">⚠️ Important Disclaimer</h4>
        <p class="maroon-text-light">This application is for educational and research purposes only. 
        The predictions should not be used as a substitute for professional 
        mental health diagnosis or treatment. If you have concerns about your 
        mental health, please consult with a qualified healthcare professional.</p>
    </div>
    """, unsafe_allow_html=True)


def get_interpretation(result):
    """Generate interpretation text based on prediction results"""
    
    prediction = result['prediction']
    confidence = result['confidence']
    probabilities = result['probabilities']
    
    interpretation = f"""
    <div class="maroon-text-dark">📋 Analysis Summary:</div>
    <p>Based on the input data, the model predicts a **{prediction}** mental health status 
    with {confidence:.1%} confidence.</p>
    
    """
    
    if confidence > 0.8:
        interpretation += "The model is highly confident in this prediction. "
    elif confidence > 0.6:
        interpretation += "The model is moderately confident in this prediction. "
    else:
        interpretation += "The model shows lower confidence in this prediction. "
    
    # Add class-specific interpretation
    if prediction.lower() in ['healthy', 'low risk', '0']:
        interpretation += """
        
        **Positive indicators** suggest good mental health status. Consider maintaining 
        current lifestyle habits and continue monitoring your well-being.
        """
    elif prediction.lower() in ['moderate', 'moderate risk', '1']:
        interpretation += """
        
        **Moderate risk** indicators suggest some areas for improvement. Consider:
        - Reducing social media usage
        - Improving sleep hygiene
        - Seeking work-life balance
        - Building self-esteem through positive activities
        """
    else:
        interpretation += """
        
        **High risk** indicators suggest significant concerns. Consider:
        - Consulting with a mental health professional
        - Implementing stress management techniques
        - Reducing social media consumption
        - Prioritizing sleep and self-care
        """
    
    return interpretation


if __name__ == "__main__":
    main()
