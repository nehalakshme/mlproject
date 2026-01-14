"""
Main Landing Page - Medical AI Analyzer
Choose between Blood Test or X-Ray analysis
"""

import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Medical AI Analyzer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for dark theme
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0a0a0a 0%, #1a1a1a 50%, #0f0f0f 100%);
        color: #ffffff;
    }
    
    /* Headers */
    h1 {
        color: #00d4ff !important;
        text-align: center;
        font-weight: 700;
        text-shadow: 0 0 20px rgba(0, 212, 255, 0.5);
        margin-bottom: 10px;
    }
    
    h2, h3 {
        color: #00d4ff !important;
        font-weight: 600;
    }
    
    /* Main content background */
    .main .block-container {
        background: transparent;
        padding-top: 2rem;
    }
    
    /* Markdown text */
    .stMarkdown {
        color: #ffffff !important;
    }
    
    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Main Header
st.markdown("""
<div style='text-align: center; padding: 40px 0;'>
    <h1 style='font-size: 4rem; margin-bottom: 20px; color: #00d4ff; text-shadow: 0 0 30px rgba(0, 212, 255, 0.6);'>
        🏥 Medical AI Analyzer
    </h1>
    <p style='font-size: 1.5rem; color: #00d4ff; font-weight: 300; margin-bottom: 10px;'>
        AI-Powered Medical Analysis System
    </p>
    <p style='color: #888888; font-size: 1rem;'>
        Choose an analysis type to get started
    </p>
</div>
""", unsafe_allow_html=True)

# Two main options
col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div style='background: linear-gradient(135deg, rgba(0, 212, 255, 0.15) 0%, rgba(0, 153, 204, 0.15) 100%);
                border: 2px solid rgba(0, 212, 255, 0.5);
                border-radius: 20px;
                padding: 40px;
                text-align: center;
                cursor: pointer;
                transition: all 0.3s ease;
                box-shadow: 0 8px 30px rgba(0, 212, 255, 0.3);
                height: 100%;'>
        <div style='font-size: 5rem; margin-bottom: 20px;'>🩸</div>
        <h2 style='color: #00d4ff; margin: 20px 0; font-size: 2rem;'>Blood Test Analyzer</h2>
        <p style='color: #cccccc; line-height: 1.8; margin: 20px 0; font-size: 1.1rem;'>
            Analyze blood test reports to identify deficiencies and match diseases with AI-powered predictions
        </p>
        <div style='margin-top: 30px;'>
            <p style='color: #00d4ff; font-size: 0.9rem;'>
                ✓ Identify deficiencies<br>
                ✓ Match disease patterns<br>
                ✓ Get confidence scores<br>
                ✓ 25+ parameters analyzed
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("🩸 Analyze Blood Test", key="blood_test", use_container_width=True, type="primary"):
        st.switch_page("pages/1_Blood_Test_Analyzer.py")

with col2:
    st.markdown("""
    <div style='background: linear-gradient(135deg, rgba(255, 193, 7, 0.15) 0%, rgba(255, 140, 0, 0.15) 100%);
                border: 2px solid rgba(255, 193, 7, 0.5);
                border-radius: 20px;
                padding: 40px;
                text-align: center;
                cursor: pointer;
                transition: all 0.3s ease;
                box-shadow: 0 8px 30px rgba(255, 193, 7, 0.3);
                height: 100%;'>
        <div style='font-size: 5rem; margin-bottom: 20px;'>📷</div>
        <h2 style='color: #ffc107; margin: 20px 0; font-size: 2rem;'>X-Ray Analyzer</h2>
        <p style='color: #cccccc; line-height: 1.8; margin: 20px 0; font-size: 1.1rem;'>
            Analyze X-Ray images to detect abnormalities and identify potential conditions using AI vision
        </p>
        <div style='margin-top: 30px;'>
            <p style='color: #ffc107; font-size: 0.9rem;'>
                ✓ Image analysis<br>
                ✓ Abnormality detection<br>
                ✓ Condition identification<br>
                ✓ AI-powered vision
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("📷 Analyze X-Ray", key="xray", use_container_width=True, type="primary"):
        st.switch_page("pages/2_XRay_Analyzer.py")

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; color: #666666; padding: 30px; background: rgba(0, 0, 0, 0.3); border-radius: 15px; margin-top: 40px;'>
    <p style='margin: 0; font-size: 0.9rem; line-height: 1.8;'>
        <strong style='color: #ffc107;'>⚠️ Medical Disclaimer:</strong><br>
        These tools are for educational and analysis purposes only.<br>
        They are <strong>NOT</strong> substitutes for professional medical advice, diagnosis, or treatment.<br>
        Always consult with qualified healthcare professionals for medical decisions.
    </p>
</div>
""", unsafe_allow_html=True)
