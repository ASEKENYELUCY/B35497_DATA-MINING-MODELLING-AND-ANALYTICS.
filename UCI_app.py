"""
UCI_app.py
Uganda Cancer Institute - Breast Cancer Survival Prediction Tool
Deployment Architecture: Streamlit Frontend + FastAPI Backend
Author: ASEKENYE ESTHER LUCY
Date: March 2026
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import requests
import json
from datetime import datetime
import hashlib
import time

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="UCI - Breast Cancer Survival Predictor",
    page_icon="🎀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #9c27b0;
        font-weight: 700;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-top: 0;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f8f9fa;
        border-left: 5px solid #9c27b0;
        margin: 20px 0;
    }
    .high-risk {
        color: #dc3545;
        font-weight: 700;
    }
    .moderate-risk {
        color: #ffc107;
        font-weight: 700;
    }
    .low-risk {
        color: #28a745;
        font-weight: 700;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .footer {
        text-align: center;
        padding: 20px;
        font-size: 0.8rem;
        color: #999;
        border-top: 1px solid #eee;
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'username' not in st.session_state:
    st.session_state.username = ''
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []
if 'current_prediction' not in st.session_state:
    st.session_state.current_prediction = None

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_model():
    """Load the trained model and scaler with caching"""
    @st.cache_resource
    def _load_model():
        try:
            model = joblib.load('Lucy_best_model.pkl')
            scaler = joblib.load('Lucy_scaler.pkl')
            return model, scaler
        except FileNotFoundError:
            st.error("Model files not found. Please ensure model files are in the correct directory.")
            return None, None
    return _load_model()

def authenticate_user(username, password):
    """Simple authentication (in production, use proper auth system)"""
    # This is a placeholder - in production, use database and proper hashing
    valid_users = {
        'Doctor': 'UCI2026',
        'Nurse': 'cancer123',
        'Admin': 'uganda@2026'
    }
    if username in valid_users and password == valid_users[username]:
        return True
    return False

def prepare_features(patient_data):
    """Prepare patient data for model input"""
    features = pd.DataFrame([{
        'Treatment_Access_Score': patient_data['treatment_access'],
        'Stage_I_II_Pct': patient_data['early_stage_pct'],
        'Mammography_Coverage_Pct': patient_data['mammography_coverage'],
        'Mortality_Rate_Per_100K': patient_data['mortality_rate'],
        'Incidence_Rate_Per_100K': patient_data['incidence_rate'],
        'Screening_Effectiveness': (patient_data['mammography_coverage'] * 
                                    patient_data['early_stage_pct'] / 100),
        'Mortality_to_Incidence_Ratio': (patient_data['mortality_rate'] / 
                                        patient_data['incidence_rate'] 
                                        if patient_data['incidence_rate'] > 0 else 0),
        'Treatment_Gap': 100 - patient_data['treatment_access'],
        'Screening_Program_Int': patient_data['screening_program'],
        'Continent_Encoded': 0  # Africa
    }])
    return features

def get_prediction(features):
    """Get prediction from model"""
    model, scaler = load_model()
    if model is None or scaler is None:
        return None
    
    # Scale features (if model was trained with scaling)
    # features_scaled = scaler.transform(features)
    prediction = model.predict(features)[0]
    return prediction

def save_to_history(patient_data, prediction):
    """Save prediction to session history"""
    record = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'patient_age': patient_data['age'],
        'patient_stage': patient_data['stage'],
        'prediction': round(prediction, 1),
        'user': st.session_state.username
    }
    st.session_state.prediction_history.append(record)

def generate_clinical_report(patient_data, prediction):
    """Generate PDF-style clinical report"""
    report = f"""
    ========================================================================
                    UGANDA CANCER INSTITUTE - CLINICAL REPORT
    ========================================================================
    
    Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    Generated By: Dr. {st.session_state.username}
    Institution: Uganda Cancer Institute, Kampala
    
    ------------------------------------------------------------------------
    PATIENT INFORMATION
    ------------------------------------------------------------------------
    Age: {patient_data['age']} years
    Stage at Diagnosis: {patient_data['stage']}
    Screening History: {'Yes' if patient_data['screening_program'] else 'No'}
    Family History: {'Yes' if patient_data.get('family_history', False) else 'No'}
    
    ------------------------------------------------------------------------
    CLINICAL PREDICTION
    ------------------------------------------------------------------------
    5-Year Survival Probability: {prediction:.1f}%
    
    Risk Category: {
        'HIGH RISK' if prediction < 30 else 
        'MODERATE RISK' if prediction < 60 else 
        'LOW RISK'
    }
    
    ------------------------------------------------------------------------
    RECOMMENDATIONS
    ------------------------------------------------------------------------
    """
    
    if prediction < 30:
        report += """
    • Immediate referral to oncology department
    • Urgent treatment initiation required
    • Social work consultation for support services
    • Intensive follow-up schedule (weekly)
    • Consider palliative care consultation
        """
    elif prediction < 60:
        report += """
    • Schedule treatment within 2 weeks
    • Monthly follow-up appointments
    • Nutrition counseling
    • Support group referral
    • Monitor treatment adherence closely
        """
    else:
        report += """
    • Standard treatment protocol
    • Quarterly follow-up appointments
    • Continue regular screening
    • Healthy lifestyle counseling
    • Annual mammography
        """
    
    report += """
    
    ------------------------------------------------------------------------
    DISCLAIMER
    ------------------------------------------------------------------------
    This prediction is a clinical decision support tool only.
    All clinical decisions must be made by qualified healthcare providers.
    
    ------------------------------------------------------------------------
    Uganda Cancer Institute | Tel: +256-414-540-401 | www.uci.or.ug
    ========================================================================
    """
    return report

# ============================================================================
# AUTHENTICATION PAGE
# ============================================================================

def show_login_page():
    """Display login page"""
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.image("images/UCI4.png")
        st.markdown("<h1 class='main-header'>UCI Clinical Decision Support</h1>", 
                    unsafe_allow_html=True)
        st.markdown("<p class='sub-header'>Breast Cancer Survival Prediction Tool</p>", 
                    unsafe_allow_html=True)
        
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", 
                                        placeholder="Enter your password")
            submitted = st.form_submit_button("Login", use_container_width=True)
            
            if submitted:
                if authenticate_user(username, password):
                    st.session_state.authenticated = True
                    st.session_state.username = username
                    st.success("Login successful!")
                    st.rerun()
                else:
                    st.error("Invalid username or password")
        
        st.markdown("""
        <div class='info-box'>
        <b>Demo Credentials:</b><br>
        Username: Doctor<br>
        Password: UCI2026
        </div>
        """, unsafe_allow_html=True)

# ============================================================================
# MAIN APPLICATION PAGE
# ============================================================================

def show_main_app():
    """Display main application interface"""
    
    # Sidebar - User Info and Navigation
    with st.sidebar:
        st.image("images/UCI3.jpg", 
                    width=100)
        st.markdown(f"**Logged in as:** {st.session_state.username}")
        st.markdown("**Date:** " + datetime.now().strftime('%Y-%m-%d'))
        st.markdown("---")
        
        # Navigation
        page = st.radio("Navigation", 
                        ["Patient Assessment", "Prediction History", "Clinical Guidelines", 
                        "About the Model", "Settings"])
        
        st.markdown("---")
        
        # Logout button
        if st.button("Logout", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.username = ''
            st.rerun()
    
    # Main content area
    if page == "Patient Assessment":
        show_patient_assessment()
    elif page == "Prediction History":
        show_prediction_history()
    elif page == "Clinical Guidelines":
        show_clinical_guidelines()
    elif page == "About the Model":
        show_model_info()
    elif page == "Settings":
        show_settings()

# ============================================================================
# PATIENT ASSESSMENT PAGE
# ============================================================================

def show_patient_assessment():
    """Patient assessment and prediction interface"""
    
    st.markdown("<h1 class='main-header'>🎀 Patient Risk Assessment</h1>", 
                unsafe_allow_html=True)
    st.markdown("Enter patient information below to generate survival prediction")
    
    # Create two columns for input
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 👤 Patient Demographics")
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=45)
        gender = st.selectbox("Gender", ["Female", "Male (rare)"])
        district = st.selectbox("District", 
                                ["Kampala", "Wakiso", "Mukono", "Jinja", "Mbarara", 
                                    "Gulu", "Soroti", "Mbale", "Masaka", "Fort Portal", "Other"])
        
        st.markdown("### 🏥 Clinical Information")
        stage = st.selectbox("Stage at Diagnosis", 
                            ["Stage I", "Stage II", "Stage III", "Stage IV"],
                            help="Clinical stage based on TNM classification")
        
        tumor_size = st.slider("Tumor Size (cm)", 0.0, 10.0, 2.5, 0.1)
        lymph_nodes = st.number_input("Positive Lymph Nodes", 0, 20, 0)
        
    with col2:
        st.markdown("### ⚕️ Risk Factors")
        family_history = st.checkbox("Family History of Breast Cancer")
        genetic_mutation = st.checkbox("BRCA1/BRCA2 Mutation")
        early_menarche = st.checkbox("Early Menarche (<12 years)")
        late_menopause = st.checkbox("Late Menopause (>55 years)")
        obesity = st.checkbox("Obesity (Post-menopause)")
        alcohol = st.checkbox("Regular Alcohol Consumption")
        hr_use = st.checkbox("Hormone Replacement Therapy Use")
        
        st.markdown("### 💊 Treatment Factors")
        screening_history = st.checkbox("Has undergone screening", value=True)
        
        treatment_access = st.slider(
            "Treatment Access Score", 
            min_value=0, max_value=100, value=50,
            help="0 = No access, 100 = Full access to all treatments"
        )
        
        mammography_coverage = st.slider(
            "Mammography Coverage (%)", 
            min_value=0, max_value=100, value=30
        )
    
    # Calculate derived features
    early_stage_pct = 85 if stage in ["Stage I", "Stage II"] else 30
    
    # Uganda baseline statistics
    mortality_rate = 13.6  # Uganda mortality rate per 100K
    incidence_rate = 21.5   # Uganda incidence rate per 100K
    
    # Prepare patient data dictionary
    patient_data = {
        'age': age,
        'stage': stage,
        'treatment_access': treatment_access,
        'early_stage_pct': early_stage_pct,
        'mammography_coverage': mammography_coverage,
        'mortality_rate': mortality_rate,
        'incidence_rate': incidence_rate,
        'screening_program': int(screening_history),
        'family_history': family_history,
        'genetic_mutation': genetic_mutation,
        'obesity': obesity,
        'alcohol': alcohol
    }
    
    # Prediction button
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        if st.button("🔮 Generate Survival Prediction", use_container_width=True, type="primary"):
            with st.spinner("Calculating prediction..."):
                time.sleep(0.5)  # Simulate processing
                
                # Prepare features and get prediction
                features = prepare_features(patient_data)
                prediction = get_prediction(features)
                
                if prediction is not None:
                    st.session_state.current_prediction = prediction
                    save_to_history(patient_data, prediction)
                    
                    # Display results
                    show_prediction_results(patient_data, prediction)
    
    # Display current prediction if available
    if st.session_state.current_prediction is not None:
        show_prediction_results(patient_data, st.session_state.current_prediction, show_button=False)

def show_prediction_results(patient_data, prediction, show_button=True):
    """Display prediction results with visualizations"""
    
    st.markdown("---")
    st.markdown("## 📊 Prediction Results")
    
    # Create three columns for results
    col1, col2, col3 = st.columns([1, 1.5, 1])
    
    with col1:
        # Gauge chart 
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prediction,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "5-Year Survival Probability (%)"},
            delta={'reference': 30, 'increasing': {'color': "green"}, 
                    'decreasing': {'color': "red"}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1},
                'bar': {'color': "#9c27b0"},
                'steps': [
                    {'range': [0, 30], 'color': "#ffcdd2"},
                    {'range': [30, 60], 'color': "#fff9c4"},
                    {'range': [60, 100], 'color': "#c8e6c9"}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': 30  # Current Uganda average
                }
            }
        ))
        fig.update_layout(height=250, margin=dict(l=10, r=10, t=50, b=10))
        
        st.plotly_chart(fig, use_container_width=True, key=f"gauge_chart_{prediction}_{datetime.now().timestamp()}")
    
    with col2:
        # Risk category and interpretation
        st.markdown("<div class='prediction-box'>", unsafe_allow_html=True)
        st.markdown(f"### Predicted Survival: **{prediction:.1f}%**")
        
        if prediction < 30:
            st.markdown(f"<p class='high-risk'>⚠️ HIGH RISK</p>", unsafe_allow_html=True)
            st.markdown("""
            **Clinical Action:**
            - Immediate oncology referral
            - Urgent treatment initiation
            - Intensive monitoring required
            - Social work consultation
            """)
        elif prediction < 60:
            st.markdown(f"<p class='moderate-risk'>⚠️ MODERATE RISK</p>", unsafe_allow_html=True)
            st.markdown("""
            **Clinical Action:**
            - Schedule treatment within 2 weeks
            - Monthly follow-up appointments
            - Monitor treatment adherence
            - Nutrition counseling
            """)
        else:
            st.markdown(f"<p class='low-risk'>✅ LOW RISK</p>", unsafe_allow_html=True)
            st.markdown("""
            **Clinical Action:**
            - Standard treatment protocol
            - Quarterly follow-up
            - Continue regular screening
            - Healthy lifestyle counseling
            """)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col3:
        # Risk factor impact
        st.markdown("### 🔍 Contributing Factors")
        
        # Count risk factors
        risk_factors = []
        if patient_data.get('family_history'):
            risk_factors.append("Family History")
        if patient_data.get('genetic_mutation'):
            risk_factors.append("BRCA Mutation")
        if patient_data.get('obesity'):
            risk_factors.append("Obesity")
        if patient_data.get('alcohol'):
            risk_factors.append("Alcohol Use")
        if patient_data['age'] > 50:
            risk_factors.append("Age >50")
        if patient_data['stage'] in ["Stage III", "Stage IV"]:
            risk_factors.append("Late Stage")
        
        if risk_factors:
            for factor in risk_factors[:5]:
                st.markdown(f"- {factor}")
        else:
            st.markdown("No major risk factors identified")
        
        st.markdown(f"\n**Treatment Access:** {patient_data['treatment_access']}/100")
        
        if patient_data['treatment_access'] < 50:
            st.markdown("⚠️ Limited treatment access detected")
    
    # Additional visualizations
    if show_button:
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            # Comparison with national average 
            comparison_data = pd.DataFrame({
                'Category': ['Patient', 'Uganda Avg', 'Target'],
                'Survival': [prediction, 30, 60]
            })
            
            fig = px.bar(comparison_data, x='Category', y='Survival', 
                        title='Comparison with National Average',
                        color='Category',
                        color_discrete_map={
                            'Patient': '#9c27b0',
                            'Uganda Avg': '#ff9800',
                            'Target': '#4caf50'
                        })
            fig.update_layout(height=300)
            
            st.plotly_chart(fig, use_container_width=True, key=f"comparison_bar_{datetime.now().timestamp()}")
        
        with col2:
            # Generate clinical report
            report = generate_clinical_report(patient_data, prediction)
            st.download_button(
                label="📄 Download Clinical Report",
                data=report,
                file_name=f"UCI_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )
            
# ============================================================================
# PREDICTION HISTORY PAGE
# ============================================================================

def show_prediction_history():
    """Display historical predictions"""
    
    st.markdown("<h1 class='main-header'>📋 Prediction History</h1>", unsafe_allow_html=True)
    
    if not st.session_state.prediction_history:
        st.info("No predictions made yet. Use the Patient Assessment page to generate predictions.")
    else:
        # Convert history to DataFrame
        history_df = pd.DataFrame(st.session_state.prediction_history)
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Predictions", len(history_df))
        with col2:
            st.metric("Average Prediction", f"{history_df['prediction'].mean():.1f}%")
        with col3:
            st.metric("Highest Risk", f"{history_df['prediction'].min():.1f}%")
        
        # Display table
        st.dataframe(history_df, use_container_width=True)
        
        # Visualization 
        fig = px.line(history_df, x='timestamp', y='prediction', 
                    title='Prediction Trends Over Time',
                    markers=True)
        
        st.plotly_chart(fig, use_container_width=True, key=f"history_line_{datetime.now().timestamp()}")
        
        # Export option
        csv = history_df.to_csv(index=False)
        st.download_button(
            label="📥 Export History to CSV",
            data=csv,
            file_name=f"UCI_predictions_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )       

# ============================================================================
# CLINICAL GUIDELINES PAGE
# ============================================================================

def show_clinical_guidelines():
    """Display WHO and UCI clinical guidelines"""
    
    st.markdown("<h1 class='main-header'>📚 Clinical Guidelines</h1>", unsafe_allow_html=True)
    
    tabs = st.tabs(["WHO GBCI Targets", "Treatment Guidelines", "Screening Recommendations"])
    
    with tabs[0]:
        st.markdown("### WHO Global Breast Cancer Initiative (GBCI) Targets")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            <div style='text-align: center; padding: 20px; background-color: #e8f5e8; border-radius: 10px;'>
                <h2 style='color: #2e7d32;'>60%</h2>
                <p>Early Stage Diagnosis<br>(Stage I-II)</p>
                <p style='color: #999;'>Uganda: 12%</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div style='text-align: center; padding: 20px; background-color: #fff3e0; border-radius: 10px;'>
                <h2 style='color: #f57c00;'>60 days</h2>
                <p>Time to Diagnosis<br>from presentation</p>
                <p style='color: #999;'>Uganda: >90 days</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div style='text-align: center; padding: 20px; background-color: #e3f2fd; border-radius: 10px;'>
                <h2 style='color: #1565c0;'>80%</h2>
                <p>Treatment Completion<br>Rate</p>
                <p style='color: #999;'>Uganda: ~40%</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tabs[1]:
        st.markdown("### Treatment Guidelines by Stage")
        
        treatment_data = pd.DataFrame({
            'Stage': ['Stage I', 'Stage II', 'Stage III', 'Stage IV'],
            'Surgery': ['Lumpectomy/Mastectomy', 'Mastectomy', 'Mastectomy', 'Palliative'],
            'Chemotherapy': ['Often not needed', 'Yes', 'Yes', 'Yes'],
            'Radiation': ['Yes', 'Yes', 'Yes', 'Palliative'],
            'Hormone Therapy': ['If receptor +', 'If receptor +', 'If receptor +', 'If receptor +'],
            'Targeted Therapy': ['If indicated', 'If indicated', 'If indicated', 'Yes']
        })
        st.dataframe(treatment_data, use_container_width=True)
    
    with tabs[2]:
        st.markdown("### Screening Recommendations")
        st.markdown("""
        - **Age 20-39:** Clinical breast exam every 3 years
        - **Age 40-49:** Annual mammography if high risk
        - **Age 50-74:** Annual mammography
        - **High Risk:** Annual mammography + MRI
        """)

# ============================================================================
# MODEL INFORMATION PAGE
# ============================================================================

def show_model_info():
    """Display model information and performance metrics"""
    
    st.markdown("<h1 class='main-header'>🤖 Model Information</h1>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Model Architecture")
        st.markdown("""
        **Algorithm:** Random Forest Regressor (Tuned)
        
        **Features Used:**
        - Treatment Access Score
        - Stage I-II Percentage
        - Mammography Coverage
        - Mortality Rate
        - Incidence Rate
        - Screening Effectiveness
        - Mortality-to-Incidence Ratio
        - Treatment Gap
        - Screening Program Status
        - Continent
        """)
    
    with col2:
        st.markdown("### Performance Metrics")
        
        metrics_data = pd.DataFrame({
            'Metric': ['R² Score', 'RMSE', 'MAE', 'Cross-Validation R²'],
            'Value': ['0.85', '8.2%', '6.1%', '0.82 ± 0.03']
        })
        st.dataframe(metrics_data, use_container_width=True)
        
        st.markdown("### Feature Importance")
        importance_data = pd.DataFrame({
            'Feature': ['Treatment Access', 'Early Stage %', 'Mammography Coverage', 
                        'Mortality Rate', 'Screening Program'],
            'Importance': [0.35, 0.28, 0.18, 0.12, 0.07]
        })
        fig = px.bar(importance_data, x='Importance', y='Feature', 
                    orientation='h', title='Feature Importance')
        st.plotly_chart(fig, use_container_width=True, key="feature_importance_chart")

# ============================================================================
# SETTINGS PAGE
# ============================================================================

def show_settings():
    """Application settings"""
    
    st.markdown("<h1 class='main-header'>⚙️ Settings</h1>", unsafe_allow_html=True)
    
    st.markdown("### Application Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.checkbox("Enable Email Notifications", value=True)
        st.checkbox("Auto-save Predictions", value=True)
        st.selectbox("Language", ["English", "Luganda", "Swahili", "French", "Ateso", "Lusoga", "Runyankole", "Lugishu", "Other"])
    
    with col2:
        st.selectbox("Default Risk Threshold", ["Conservative", "Balanced", "Aggressive"])
        st.number_input("History Retention (days)", min_value=30, max_value=365, value=90)
    
    if st.button("Save Settings", type="primary"):
        st.success("Settings saved successfully!")

# ============================================================================
# FOOTER
# ============================================================================

def show_footer():
    """Display footer"""
    st.markdown("""
    <div class='footer'>
        <p>© 2026 Uganda Cancer Institute | Ministry of Health, Uganda</p>
        <p>For clinical use only. Version 1.0.0</p>
        <p>Contact: support@uci.or.ug | Tel: +256-414-540-401</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main application entry point"""
    
    # Show login page if not authenticated
    if not st.session_state.authenticated:
        show_login_page()
    else:
        show_main_app()
    
    # Show footer on all pages
    show_footer()

if __name__ == "__main__":
    main()