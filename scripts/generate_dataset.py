import pandas as pd
import numpy as np
import os

# Configuration
NUM_SAMPLES_PER_CLASS = 1000
TASTE_PROFILES = {
    'Sweet':  {'tds_mean': 150, 'tds_std': 20, 'mq135_mean': 200, 'mq135_std': 30},
    'Sour':   {'tds_mean': 400, 'tds_std': 50, 'mq135_mean': 500, 'mq135_std': 60},
    'Salty':  {'tds_mean': 800, 'tds_std': 100, 'mq135_mean': 250, 'mq135_std': 40},
    'Bitter': {'tds_mean': 500, 'tds_std': 60, 'mq135_mean': 750, 'mq135_std': 90},
    'Umami':  {'tds_mean': 650, 'tds_std': 80, 'mq135_mean': 600, 'mq135_std': 70}
}
OUTPUT_DIR = '../data'
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'e_tongue_dataset.csv')

def generate_sensor_features(mean, std, num_readings=10):
    """Generates a series of readings and calculates statistical features."""
    readings = np.random.normal(loc=mean, scale=std, size=num_readings)
    readings[readings < 0] = 0 # Sensor readings cannot be negative
    return {
        'avg': np.mean(readings),
        'peak': np.max(readings),
        'std': np.std(readings)
    }

def generate_dataset():
    """Generates the full dataset and saves it to a CSV file."""
    print("Generating synthetic E-Tongue dataset...")
    all_data = []
    for label, params in TASTE_PROFILES.items():
        for _ in range(NUM_SAMPLES_PER_CLASS):
            tds_features = generate_sensor_features(params['tds_mean'], params['tds_std'])
            mq135_features = generate_sensor_features(params['mq135_mean'], params['mq135_std'])
            
            row = {
                'avg_tds': tds_features['avg'],
                'peak_tds': tds_features['peak'],
                'std_tds': tds_features['std'],
                'avg_mq135': mq135_features['avg'],
                'peak_mq135': mq135_features['peak'],
                'std_mq135': mq135_features['std'],
                'label': label
            }
            all_data.append(row)
            
    df = pd.DataFrame(all_data)
    
    # Ensure the output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Dataset successfully generated with {len(df)} samples.")
    print(f"Saved to: {os.path.abspath(OUTPUT_FILE)}")

if __name__ == "__main__":
    generate_dataset()
