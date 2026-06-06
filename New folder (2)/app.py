import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

# Set page config
st.set_page_config(page_title="Energy Consumption Predictor", layout="wide")

# ------------------------------
# Generate Sample Dataset
# ------------------------------
np.random.seed(42)

data = pd.DataFrame({
    'Temperature': np.random.randint(20, 40, 300),
    'Humidity': np.random.randint(30, 80, 300),
    'Occupancy': np.random.randint(1, 6, 300),
    'Appliance_Usage_Hours': np.random.randint(1, 10, 300),
    'AC_Usage_Hours': np.random.randint(0, 8, 300),
    'Building_Area': np.random.randint(500, 2000, 300),
    'Insulation_Type': np.random.randint(0, 3, 300),
    'Electric_Vehicles': np.random.randint(0, 3, 300),
    'Day_Type': np.random.randint(0, 2, 300),
    'Solar_Panels': np.random.randint(0, 2, 300)
})

# Create Target Variable
data['High_Consumption'] = (
    data['Appliance_Usage_Hours'] +
    data['AC_Usage_Hours'] +
    data['Occupancy']
) > 10

data['High_Consumption'] = data['High_Consumption'].astype(int)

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

# Make predictions on test set for visualization
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# ------------------------------
# Streamlit UI
# ------------------------------
st.title("🏢 Energy Consumption Prediction Dashboard")
st.markdown("---")

# Create tabs for different visualizations
tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "📈 Model Performance", "🔮 Make Prediction", "📉 Feature Analysis"])

with tab1:
    st.header("Dataset Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Sample Data")
        st.dataframe(data.head(10))
        
    with col2:
        st.subheader("Target Distribution")
        fig, ax = plt.subplots()
        data['High_Consumption'].value_counts().plot(kind='bar', color=['green', 'red'])
        plt.title('High vs Low Energy Consumption Distribution')
        plt.xlabel('Consumption Type (0=Low, 1=High)')
        plt.ylabel('Count')
        st.pyplot(fig)
    
    st.subheader("Feature Correlations")
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(data.corr(), annot=True, cmap='coolwarm', center=0, ax=ax)
    plt.title('Correlation Matrix of Features')
    st.pyplot(fig)

with tab2:
    st.header("Model Performance Metrics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Confusion Matrix
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        st.pyplot(fig)
    
    with col2:
        # ROC Curve
        st.subheader("ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots()
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        st.pyplot(fig)
    
    # Classification Report
    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df)

    # Feature Importance
    st.subheader("Feature Importance")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': abs(model.coef_[0])
    }).sort_values('importance', ascending=False)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=feature_importance.head(10), x='importance', y='feature', palette='viridis')
    plt.title('Top 10 Most Important Features')
    plt.xlabel('Absolute Coefficient Value')
    st.pyplot(fig)

with tab3:
    st.header("Make a Prediction")
    st.write("Enter the input features to predict energy consumption")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        temperature = st.slider("🌡️ Temperature (°C)", 20, 40, 30)
        humidity = st.slider("💧 Humidity (%)", 30, 80, 50)
        occupancy = st.slider("👥 Occupancy", 1, 6, 3)
    
    with col2:
        appliance_usage = st.slider("🔌 Appliance Usage Hours", 1, 10, 5)
        ac_usage = st.slider("❄️ AC Usage Hours", 0, 8, 3)
        building_area = st.slider("🏠 Building Area (sq.m)", 500, 2000, 1000)
    
    with col3:
        insulation = st.selectbox("🧱 Insulation Type", options=[0, 1, 2], format_func=lambda x: ["Poor", "Medium", "Good"][x])
        ev = st.slider("🚗 Electric Vehicles Charging", 0, 3, 1)
        day_type = st.selectbox("📅 Day Type", options=[0, 1], format_func=lambda x: ["Weekday", "Weekend"][x])
        solar = st.selectbox("☀️ Solar Panels", options=[0, 1], format_func=lambda x: ["No", "Yes"][x])
    
    # Prepare Input Data
    input_data = np.array([[temperature, humidity, occupancy,
                           appliance_usage, ac_usage, building_area,
                           insulation, ev, day_type, solar]])
    
    input_scaled = scaler.transform(input_data)
    
    # Prediction
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)
    
    # ------------------------------
    # Output with Visualizations
    # ------------------------------
    if st.button("🔮 Predict Energy Consumption", type="primary"):
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Prediction Result Card
            if prediction[0] == 1:
                st.error("⚡ **HIGH Energy Consumption Predicted**")
                st.markdown("⚠️ This building is likely to consume high energy!")
            else:
                st.success("🌱 **LOW Energy Consumption Predicted**")
                st.markdown("✅ This building is energy efficient!")
        
        with col2:
            # Probability Gauge
            fig, ax = plt.subplots(figsize=(6, 3))
            categories = ['Low Consumption', 'High Consumption']
            values = [probability[0][0]*100, probability[0][1]*100]
            colors = ['green', 'red']
            
            bars = plt.bar(categories, values, color=colors)
            plt.ylabel('Probability (%)')
            plt.title('Prediction Probabilities')
            plt.ylim(0, 100)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.1f}%', ha='center', va='bottom')
            
            st.pyplot(fig)
        
        # Feature Contribution Analysis
        st.subheader("Feature Contribution Analysis")
        
        # Get feature contributions
        contributions = model.coef_[0] * input_scaled[0]
        contrib_df = pd.DataFrame({
            'Feature': X.columns,
            'Contribution': contributions
        }).sort_values('Contribution', ascending=False)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ['red' if x > 0 else 'green' for x in contrib_df['Contribution']]
        plt.barh(contrib_df['Feature'], contrib_df['Contribution'], color=colors)
        plt.xlabel('Contribution to High Consumption')
        plt.title('How Each Feature Influences the Prediction')
        plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        plt.grid(True, alpha=0.3)
        st.pyplot(fig)

with tab4:
    st.header("Feature Analysis")
    
    # Select feature to analyze
    feature_to_plot = st.selectbox("Select feature to analyze", X.columns)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Distribution by consumption type
        fig, ax = plt.subplots()
        for consumption_type in [0, 1]:
            subset = data[data['High_Consumption'] == consumption_type]
            plt.hist(subset[feature_to_plot], alpha=0.5, 
                    label=['Low Consumption', 'High Consumption'][consumption_type],
                    bins=20)
        plt.xlabel(feature_to_plot)
        plt.ylabel('Frequency')
        plt.title(f'Distribution of {feature_to_plot} by Consumption Type')
        plt.legend()
        st.pyplot(fig)
    
    with col2:
        # Box plot
        fig, ax = plt.subplots()
        data.boxplot(column=feature_to_plot, by='High_Consumption', ax=ax)
        plt.title(f'Box Plot of {feature_to_plot}')
        plt.suptitle('')
        plt.xlabel('Consumption Type (0=Low, 1=High)')
        plt.ylabel(feature_to_plot)
        st.pyplot(fig)
    
    # Pairplot for selected features (limited to avoid performance issues)
    if st.checkbox("Show correlation with other features"):
        selected_features = st.multiselect("Select features for pairplot", 
                                          X.columns.tolist(), 
                                          default=X.columns[:3].tolist())
        if selected_features:
            fig = plt.figure(figsize=(10, 8))
            plot_data = data[selected_features + ['High_Consumption']]
            sns.pairplot(plot_data, hue='High_Consumption')
            st.pyplot(fig)

# Footer 
st.markdown("---")
st.markdown("📊 Energy Consumption Prediction Dashboard | Built with Streamlit")