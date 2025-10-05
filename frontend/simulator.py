import requests
import time
import random
import numpy as np

# --- Configuration ---
API_URL = "http://127.0.0.1:5000/predict"
SLEEP_INTERVAL = 5  # Time in seconds between readings

# Taste profiles to generate realistic data
TASTE_PROFILES = {
    'Sweet':  {'tds_mean': 150, 'tds_std': 20, 'mq135_mean': 200, 'mq135_std': 30},
    'Sour':   {'tds_mean': 400, 'tds_std': 50, 'mq135_mean': 500, 'mq135_std': 60},
    'Salty':  {'tds_mean': 800, 'tds_std': 100, 'mq135_mean': 250, 'mq135_std': 40},
    'Bitter': {'tds_mean': 500, 'tds_std': 60, 'mq135_mean': 750, 'mq135_std': 90},
    'Umami':  {'tds_mean': 650, 'tds_std': 80, 'mq135_mean': 600, 'mq135_std': 70}
}

def generate_sensor_features(mean, std, num_readings=10):
    """Generates a series of readings and calculates statistical features."""
    readings = np.random.normal(loc=mean, scale=std, size=num_readings)
    readings[readings < 0] = 0 # Sensor readings can't be negative
    return {
        'avg': np.mean(readings),
        'peak': np.max(readings),
        'std': np.std(readings)
    }

def run_simulator():
    """Main loop to send data to the API."""
    print("--- 🧪 E-Tongue Live Sensor Simulator Started ---")
    print(f"Sending a new reading to {API_URL} every {SLEEP_INTERVAL} seconds.")
    print("Press Ctrl+C to stop.")

    while True:
        try:
            # 1. Pick a random taste to simulate
            simulated_taste = random.choice(list(TASTE_PROFILES.keys()))
            profile = TASTE_PROFILES[simulated_taste]
            
            print(f"\nSimulating a '{simulated_taste}' reading...")

            # 2. Generate features based on the profile
            tds_features = generate_sensor_features(profile['tds_mean'], profile['tds_std'])
            mq135_features = generate_sensor_features(profile['mq135_mean'], profile['mq135_std'])
            
            # 3. Create the JSON payload
            payload = {
                'avg_tds': tds_features['avg'],
                'peak_tds': tds_features['peak'],
                'std_tds': tds_features['std'],
                'avg_mq135': mq135_features['avg'],
                'peak_mq135': mq135_features['peak'],
                'std_mq135': mq135_features['std'],
            }

            # 4. Send the POST request to the backend
            response = requests.post(API_URL, json=payload)
            response.raise_for_status() # Raise an exception for bad status codes

            print(f"   -> Sent data")
            print(f"   <- Received prediction: {response.json()['prediction']}")

            # 5. Wait for the next interval
            time.sleep(SLEEP_INTERVAL)

        except requests.exceptions.RequestException as e:
            print(f"\n❌ Error connecting to the backend: {e}")
            print("Is the Flask server running? Retrying in 10 seconds...")
            time.sleep(10)
        except KeyboardInterrupt:
            print("\n--- Simulator stopped. ---")
            break

if __name__ == "__main__":
    run_simulator()
