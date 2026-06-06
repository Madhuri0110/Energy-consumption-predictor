import pandas as pd
import numpy as np
from datetime import datetime

# Set seed for reproducibility
np.random.seed(42)

# Generate 500 samples
n_samples = 500

# Create realistic data with correlations
data = pd.DataFrame({
    'Temperature': np.random.normal(28, 5, n_samples).clip(20, 40).astype(int),
    'Humidity': np.random.normal(55, 12, n_samples).clip(30, 80).astype(int),
    'Occupancy': np.random.poisson(3, n_samples).clip(1, 6).astype(int),
    'Appliance_Usage_Hours': np.random.normal(5, 2, n_samples).clip(1, 10).astype(int),
    'AC_Usage_Hours': np.random.normal(3, 2, n_samples).clip(0, 8).astype(int),
    'Building_Area': np.random.normal(1200, 350, n_samples).clip(500, 2000).astype(int),
    'Insulation_Type': np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.4, 0.3]),
    'Electric_Vehicles': np.random.poisson(1, n_samples).clip(0, 3).astype(int),
    'Day_Type': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),  # 70% weekdays
    'Solar_Panels': np.random.choice([0, 1], n_samples, p=[0.6, 0.4])  # 40% have solar
})

# Calculate energy score based on multiple factors
energy_score = (
    data['Temperature'] * 0.15 +
    data['Appliance_Usage_Hours'] * 0.20 +
    data['AC_Usage_Hours'] * 0.25 +
    data['Occupancy'] * 0.10 +
    data['Electric_Vehicles'] * 0.15 -
    data['Insulation_Type'] * 2.0 -
    data['Solar_Panels'] * 3.0 +
    np.random.normal(0, 2, n_samples)  # Add some noise
)

# Normalize score to create binary target
score_threshold = np.percentile(energy_score, 50)  # Median as threshold
data['High_Consumption'] = (energy_score > score_threshold).astype(int)

# Add some business rules to make it more realistic
# High temperature + poor insulation + high AC = definitely high consumption
high_risk_condition = (
    (data['Temperature'] > 32) & 
    (data['Insulation_Type'] == 0) & 
    (data['AC_Usage_Hours'] > 5)
)
data.loc[high_risk_condition, 'High_Consumption'] = 1

# Solar panels + good insulation + low usage = definitely low consumption
low_risk_condition = (
    (data['Solar_Panels'] == 1) & 
    (data['Insulation_Type'] == 2) & 
    (data['Appliance_Usage_Hours'] < 4)
)
data.loc[low_risk_condition, 'High_Consumption'] = 0

# Shuffle the data
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Display first few rows and info
print("Dataset Shape:", data.shape)
print("\nFirst 10 rows:")
print(data.head(10))
print("\nTarget Distribution:")
print(data['High_Consumption'].value_counts(normalize=True))
print("\nFeature Statistics:")
print(data.describe())

# Save to Excel
filename = f'energy_training_data_500_samples.xlsx'
data.to_excel(filename, index=False)
print(f"\n✅ Excel file saved as: {filename}")