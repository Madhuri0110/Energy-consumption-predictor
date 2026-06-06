import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import time

# ------------------------------
# Page Configuration
# ------------------------------
st.set_page_config(
    page_title="Energy Consumption Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------
# Custom CSS for Styling
# ------------------------------
st.markdown("""
    <style>
    /* Main container styling */
    .main {
        padding: 0rem 1rem;
    }
    
    /* Title styling with gradient */
    .gradient-title {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
        animation: fadeIn 1.5s ease-in;
    }
    
    /* Subtitle styling */
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
        animation: slideIn 1s ease-out;
    }
    
    /* Card styling */
    .card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        padding: 2rem;
        color: white;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        animation: float 3s ease-in-out infinite;
    }
    
    /* Metric card styling */
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 1.2rem;
        font-weight: bold;
        padding: 0.75rem 2rem;
        border-radius: 50px;
        border: none;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        transition: all 0.3s ease;
        width: 100%;
        animation: pulse 2s infinite;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    .sidebar-title {
        font-size: 1.5rem;
        font-weight: bold;
        color: #333;
        margin-bottom: 1rem;
        text-align: center;
    }
    
    /* Animations */
    @keyframes fadeIn {
        0% { opacity: 0; }
        100% { opacity: 1; }
    }
    
    @keyframes slideIn {
        0% { transform: translateY(-20px); opacity: 0; }
        100% { transform: translateY(0); opacity: 1; }
    }
    
    @keyframes float {
        0% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
        100% { transform: translateY(0px); }
    }
    
    @keyframes pulse {
        0% { box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4); }
        50% { box-shadow: 0 4px 25px rgba(102, 126, 234, 0.8); }
        100% { box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4); }
    }
    
    /* Success/Info message styling */
    .stSuccess {
        border-radius: 10px;
        animation: slideIn 0.5s ease-out;
    }
    
    /* Progress bar styling */
    .stProgress > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Tooltip styling */
    .tooltip {
        position: relative;
        display: inline-block;
        border-bottom: 1px dotted #667eea;
    }
    
    .tooltip .tooltiptext {
        visibility: hidden;
        width: 200px;
        background-color: #333;
        color: #fff;
        text-align: center;
        border-radius: 6px;
        padding: 5px;
        position: absolute;
        z-index: 1;
        bottom: 125%;
        left: 50%;
        margin-left: -100px;
        opacity: 0;
        transition: opacity 0.3s;
    }
    
    .tooltip:hover .tooltiptext {
        visibility: visible;
        opacity: 1;
    }
    </style>
""", unsafe_allow_html=True)

# ------------------------------
# Generate Sample Dataset
# ------------------------------
np.random.seed(42)

@st.cache_data
def load_data():
    try:
        # Load from Excel file
        data = pd.read_excel('energy_training_data_500_samples.xlsx')
        
        # Ensure correct data types
        data['Insulation_Type'] = data['Insulation_Type'].astype(int)
        data['Day_Type'] = data['Day_Type'].astype(int)
        data['Solar_Panels'] = data['Solar_Panels'].astype(int)
        data['High_Consumption'] = data['High_Consumption'].astype(int)
        
        st.success(f"✅ Loaded {len(data)} samples from Excel file!")
        return data
    except FileNotFoundError:
        st.error("Excel file not found! Using synthetic data instead.")
        # Fallback to synthetic data generation
        return generate_synthetic_data()

    data = pd.DataFrame({
        'Temperature': np.random.randint(20, 40, 1000),
        'Humidity': np.random.randint(30, 80, 1000),
        'Occupancy': np.random.randint(1, 6, 1000),
        'Appliance_Usage_Hours': np.random.randint(1, 10, 1000),
        'AC_Usage_Hours': np.random.randint(0, 8, 1000),
        'Building_Area': np.random.randint(500, 2000, 1000),
        'Insulation_Type': np.random.randint(0, 3, 1000),
        'Electric_Vehicles': np.random.randint(0, 3, 1000),
        'Day_Type': np.random.randint(0, 2, 1000),
        'Solar_Panels': np.random.randint(0, 2, 1000)
    })
    
    # Create Target Variable
    data['High_Consumption'] = (
        data['Appliance_Usage_Hours'] +
        data['AC_Usage_Hours'] +
        data['Occupancy']
    ) > 10
    
    data['High_Consumption'] = data['High_Consumption'].astype(int)
    
    return data

data = load_data()

# ------------------------------
# Train Model
# ------------------------------
X = data.drop('High_Consumption', axis=1)
y = data['High_Consumption']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

# ------------------------------
# Header Section with Animation
# ------------------------------
st.markdown('<h1 class="gradient-title">⚡ Energy Consumption Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Predict whether your building will have HIGH or LOW energy consumption based on various factors</p>', unsafe_allow_html=True)

# ------------------------------
# Sidebar with Enhanced Styling
# ------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-title">📊 Input Parameters</div>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Create tabs in sidebar for better organization
    tab1, tab2, tab3 = st.tabs(["🏠 Building", "🌡️ Environment", "⚡ Usage"])
    
    with tab1:
        building_area = st.slider("Building Area (sq.m)", 500, 2000, 1000, 
                                 help="Total floor area of the building")
        insulation = st.selectbox("Insulation Type", ["Poor", "Medium", "Good"], 
                                 help="Quality of building insulation")
        insulation_map = {"Poor": 0, "Medium": 1, "Good": 2}
        
    with tab2:
        temperature = st.slider("Temperature (°C)", 20, 40, 30,
                              help="Outside temperature")
        humidity = st.slider("Humidity (%)", 30, 80, 50,
                           help="Relative humidity level")
        
    with tab3:
        occupancy = st.slider("Occupancy", 1, 6, 3,
                            help="Number of people in the building")
        appliance_usage = st.slider("Appliance Usage (hours)", 1, 10, 5,
                                  help="Daily appliance usage hours")
        ac_usage = st.slider("AC Usage (hours)", 0, 8, 3,
                           help="Daily AC usage hours")
        ev = st.slider("Electric Vehicles Charging", 0, 3, 1,
                      help="Number of EVs charging")
        day_type = st.selectbox("Day Type", ["Weekday", "Weekend"],
                              help="Type of day")
        solar = st.selectbox("Solar Panels", ["No", "Yes"],
                           help="Does the building have solar panels?")
    
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #666; font-size: 0.9rem;'>
            Made with ❤️ using Streamlit
        </div>
    """, unsafe_allow_html=True)

# ------------------------------
# Main Content Area
# ------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
        <div class="metric-card">
            <h3>🏢 Building Stats</h3>
            <h2>{}</h2>
            <p>Area (sq.m)</p>
        </div>
    """.format(building_area), unsafe_allow_html=True)

with col2:
    st.markdown("""
        <div class="metric-card">
            <h3>👥 Occupancy</h3>
            <h2>{}</h2>
            <p>People</p>
        </div>
    """.format(occupancy), unsafe_allow_html=True)

with col3:
    st.markdown("""
        <div class="metric-card">
            <h3>⚡ Total Usage</h3>
            <h2>{}</h2>
            <p>Hours</p>
        </div>
    """.format(appliance_usage + ac_usage), unsafe_allow_html=True)

# ------------------------------
# Prediction Button with Animation
# ------------------------------
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button("🔮 Predict Energy Consumption", key="predict")

# ------------------------------
# Prepare Input Data
# ------------------------------
input_data = np.array([[
    temperature, 
    humidity, 
    occupancy,
    appliance_usage, 
    ac_usage, 
    building_area,
    insulation_map[insulation], 
    ev, 
    0 if day_type == "Weekday" else 1, 
    0 if solar == "No" else 1
]])

input_scaled = scaler.transform(input_data)

# ------------------------------
# Enhanced Output with Visualizations
# ------------------------------
if predict_button:
    # Show loading animation
    with st.spinner("Analyzing energy consumption patterns..."):
        time.sleep(1.5)  # Simulate processing
        prediction = model.predict(input_scaled)
        probability = model.predict_proba(input_scaled)
    
    # Create columns for output
    col1, col2 = st.columns(2)
    
    with col1:
        # Result card with animation
        if prediction[0] == 1:
            st.markdown("""
                <div class="card" style="background: linear-gradient(135deg, #ff6b6b 0%, #c92a2a 100%);">
                    <h2 style='text-align: center;'>⚡ HIGH Energy Consumption</h2>
                    <p style='text-align: center; font-size: 1.2rem;'>Warning: Your energy usage is above threshold!</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
                <div class="card" style="background: linear-gradient(135deg, #51cf66 0%, #2b8a3e 100%);">
                    <h2 style='text-align: center;'>🌱 LOW Energy Consumption</h2>
                    <p style='text-align: center; font-size: 1.2rem;'>Great! Your energy usage is efficient.</p>
                </div>
            """, unsafe_allow_html=True)
    
    with col2:
        # Create gauge chart for probability
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = probability[0][1] * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "High Consumption Probability", 'font': {'size': 24}},
            delta = {'reference': 50},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': "darkblue"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 30], 'color': '#51cf66'},
                    {'range': [30, 70], 'color': '#ffd43b'},
                    {'range': [70, 100], 'color': '#ff6b6b'}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        
        fig.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=50, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            font={'color': "darkblue", 'family': "Arial"}
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Detailed probability breakdown
    st.markdown("---")
    st.subheader("📊 Detailed Probability Analysis")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="Low Consumption Probability",
            value=f"{probability[0][0]*100:.1f}%",
            delta=f"{-50 + probability[0][0]*100:.1f}% from threshold"
        )
    
    with col2:
        st.metric(
            label="High Consumption Probability",
            value=f"{probability[0][1]*100:.1f}%",
            delta=f"{probability[0][1]*100 - 50:.1f}% from threshold"
        )
    
    with col3:
        confidence = max(probability[0]) * 100
        st.metric(
            label="Prediction Confidence",
            value=f"{confidence:.1f}%",
            delta=f"{confidence - 50:.1f}% above baseline"
        )
    
    # Feature importance visualization
    st.markdown("---")
    st.subheader("🔍 Key Factors Influencing Prediction")
    
    # Create feature importance chart
    feature_names = ['Temperature', 'Humidity', 'Occupancy', 'Appliance Usage', 
                    'AC Usage', 'Building Area', 'Insulation', 'EV Charging', 
                    'Day Type', 'Solar Panels']
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': np.abs(model.coef_[0])
    }).sort_values('Importance', ascending=True)
    
    fig2 = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                  title='Feature Importance Analysis',
                  color='Importance',
                  color_continuous_scale=['#51cf66', '#ffd43b', '#ff6b6b'])
    
    fig2.update_layout(
        height=400,
        showlegend=False,
        xaxis_title="Absolute Coefficient Value",
        yaxis_title="Features",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    
    st.plotly_chart(fig2, use_container_width=True)
    
    # Energy saving tips based on prediction
    st.markdown("---")
    st.subheader("💡 Energy Saving Tips")
    
    if prediction[0] == 1:
        tips = [
            "🌡️ Consider increasing AC temperature by 2°C to save energy",
            "💡 Use energy-efficient appliances during off-peak hours",
            "🏠 Improve building insulation to reduce cooling needs",
            "☀️ Maximize natural light during daytime",
            "⚡ Unplug devices when not in use to avoid phantom load"
        ]
    else:
        tips = [
            "🌟 Keep up the good work! You're energy efficient",
            "📊 Monitor your usage patterns to maintain efficiency",
            "🔄 Consider smart thermostats for better control",
            "🌱 Share your energy-saving habits with others",
            "⚡ Look into renewable energy options for more savings"
        ]
    
    for tip in tips:
        st.info(tip)
    
    # Add download button for report
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        report_data = {
            'Prediction': 'High' if prediction[0] == 1 else 'Low',
            'Probability': f"{probability[0][1]*100:.2f}%",
            'Temperature': temperature,
            'Humidity': humidity,
            'Occupancy': occupancy,
            'Appliance_Usage': appliance_usage,
            'AC_Usage': ac_usage,
            'Building_Area': building_area,
            'Insulation': insulation,
            'EV_Charging': ev,
            'Day_Type': day_type,
            'Solar_Panels': solar
        }
        
        report_df = pd.DataFrame([report_data])
        csv = report_df.to_csv(index=False)
        
        st.download_button(
            label="📥 Download Prediction Report",
            data=csv,
            file_name=f"energy_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            key="download"
        )

# Add footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; font-size: 0.9rem; padding: 1rem;'>
        <p>⚡ Energy Consumption Predictor v2.0 | Powered by Machine Learning</p>
        <p>📊 This tool uses Logistic Regression to predict energy consumption patterns</p>
    </div>
""", unsafe_allow_html=True)