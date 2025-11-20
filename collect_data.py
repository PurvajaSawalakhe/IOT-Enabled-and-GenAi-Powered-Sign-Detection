import serial
import csv
import time
import numpy as np
import os

# --- Configuration ---
COM_PORT = 'COM5'
BAUD_RATE = 115200
# --- FINAL SETTINGS ---
WINDOW_SECONDS = 1.5    # The "movie" length of your gesture
COUNTDOWN_TIME = 1   # (Reduced from 3.0) Time to get ready
# ----------------------
FILE_NAME = 'final_expert_dataset.csv' 

HEADER = [
    # 24 features for Flex Sensors
    'F1_mean', 'F1_std', 'F1_max', 'F1_min', 'F2_mean', 'F2_std', 'F2_max', 'F2_min',
    'F3_mean', 'F3_std', 'F3_max', 'F3_min', 'F4_mean', 'F4_std', 'F4_max', 'F4_min',
    'F5_mean', 'F5_std', 'F5_max', 'F5_min', 'F6_mean', 'F6_std', 'F6_max', 'F6_min',
    # 12 features for Gyroscope
    'GyrX_mean', 'GyrX_std', 'GyrX_max', 'GyrX_min', 'GyrY_mean', 'GyrY_std', 'GyrY_max', 'GyrY_min',
    'GyrZ_mean', 'GyrZ_std', 'GyrZ_max', 'GyrZ_min',
    # 16 "Relational Features"
    'F1_F2_diff', 'F2_F3_diff', 'F3_F4_diff', 'F4_F5_diff', 'F5_F6_diff',
    'F1_F2_ratio', 'F2_F3_ratio', 'F3_F4_ratio', 'F4_F5_ratio', 'F5_F6_ratio',
    'F_all_mean', 'F_all_std', 'F_palm_mean', 'F_palm_std',
    'F_thumb_palm_ratio', 'F_pinky_palm_ratio',
    'word'
]

def calculate_features(data_window):
    if not data_window: return None
    np_data = np.array(data_window)
    if np_data.shape[1] != 9: return None

    # 1. Basic stats
    means = np.mean(np_data, axis=0)
    stds = np.std(np_data, axis=0)
    maxs = np.max(np_data, axis=0)
    mins = np.min(np_data, axis=0)
    original_features = []
    for i in range(9):
        original_features.extend([means[i], stds[i], maxs[i], mins[i]])
    
    # 2. Relational Features
    f_means = means[0:6]
    diffs = [
        f_means[0] - f_means[1], f_means[1] - f_means[2], f_means[2] - f_means[3],
        f_means[3] - f_means[4], f_means[4] - f_means[5],
    ]
    ratios = [
        f_means[0] / (f_means[1] + 1e-6), f_means[1] / (f_means[2] + 1e-6),
        f_means[2] / (f_means[3] + 1e-6), f_means[3] / (f_means[4] + 1e-6),
        f_means[4] / (f_means[5] + 1e-6),
    ]
    f_all_mean = np.mean(f_means)
    f_all_std = np.std(f_means)
    f_palm_means = f_means[1:4] # F2, F3, F4
    f_palm_mean = np.mean(f_palm_means)
    f_palm_std = np.std(f_palm_means)
    f_thumb_palm_ratio = f_means[0] / (f_palm_mean + 1e-6)
    f_pinky_palm_ratio = f_means[4] / (f_palm_mean + 1e-6)
    overall_features = [
        f_all_mean, f_all_std, f_palm_mean, f_palm_std,
        f_thumb_palm_ratio, f_pinky_palm_ratio
    ]
    
    # 3. Combine
    all_features = original_features + diffs + ratios + overall_features
    return all_features


def initialize_csv():
    if not os.path.exists(FILE_NAME):
        with open(FILE_NAME, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
        print(f"Created new expert file: {FILE_NAME}")
    else:
        # We must still append if we are re-calibrating
        print(f"File '{FILE_NAME}' already exists. Appending data.")


def main():
    initialize_csv()
    try:
        ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
        print(f"Connected to {COM_PORT} at {BAUD_RATE} baud.")
        time.sleep(2) 
        ser.flushInput()
        print("Ready to collect data.\n")
    except serial.SerialException as e:
        print(f"Error: Could not open port {COM_PORT}.")
        return

    while True:
        word_label = input("Enter the word GROUP (e.g., 'HELLO', 'NEUTRAL') (or 'q' to quit): ")
        if word_label.lower() == 'q':
            break

        while True:
            try:
                num_samples_str = input(f"How many samples of '{word_label}' do you want to collect? ")
                num_samples = int(num_samples_str)
                if num_samples > 0:
                    break
            except ValueError:
                print("Invalid input. Please enter a number.")

        print(f"\nPrepare to collect {num_samples} samples for '{word_label}'.")
        input("Press Enter when you are ready to begin the batch...")

        for i in range(num_samples):
            print(f"\n--- Starting Sample {i + 1} of {num_samples} for '{word_label}' ---")

            # --- REDUCED 1.5 SECOND COUNTDOWN ---
            print("Get ready...")
            time.sleep(COUNTDOWN_TIME) 
            
            print("RECORDING...      ", end='\r')
            
            data_window = []
            start_time = time.time()
            ser.flushInput() 
            
            while time.time() - start_time < WINDOW_SECONDS: # Now 1.5 second
                try:
                    line = ser.readline().decode('utf-8').strip()
                    if line:
                        values = [float(v) for v in line.split(',')]
                        if len(values) == 9:
                            data_window.append(values)
                except Exception:
                    pass

            print(f"DONE. Collected {len(data_window)} sensor readings.")

            if not data_window:
                print("No data collected for this window. Skipping.")
                continue
            
            features = calculate_features(data_window)

            if features:
                features_with_label = features + [word_label]
                with open(FILE_NAME, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(features_with_label)
                print(f"Successfully saved sample {i + 1}.")
            else:
                print("Failed to calculate features. Skipping sample.")
            
            time.sleep(0.5) # Short pause between samples

        print(f"\n--- Batch for '{word_label}' complete! --- \n")

    ser.close()
    print("Serial port closed. Exiting.")

if __name__ == "__main__":
    main()