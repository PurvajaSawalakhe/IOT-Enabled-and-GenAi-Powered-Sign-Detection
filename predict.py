# import serial
# import time
# import numpy as np
# import joblib
# import google.generativeai as genai

# # --- 1. CONFIGURATION ---
# GOOGLE_API_KEY = 'AIzaSyDIAtG2m4FUJCDparY76-vd1Szn2IWiVyc' # Paste your key here
# COM_PORT = 'COM5'
# BAUD_RATE = 115200
# WINDOW_SECONDS = 1.5    # Must match the collection script
# # ---------------------

# # --- 2. LOAD YOUR MODELS ---
# print("Loading expert model, scaler, and encoder...")
# try:
#     model = joblib.load("sign_model.joblib")
#     scaler = joblib.load("scaler.joblib")
#     le = joblib.load("label_encoder.joblib")
# except FileNotFoundError:
#     print("Error: Model files not found. Did you run 'train_model.py' first?")
#     exit()

# CLASS_NAMES = le.classes_
# print(f"Models loaded. Ready to predict for: {CLASS_NAMES}")

# # --- 3. CONFIGURE THE GenAI MODEL ---
# try:
#     genai.configure(api_key=GOOGLE_API_KEY)
#     genai_model = genai.GenerativeModel('models/gemini-pro-latest') 
# except Exception as e:
#     print("Warning: GenAI model could not be configured. Check API key.")
#     print(f"Error: {e}")
#     genai_model = None 

# # (GenAI Prompt and generate_sentences function are unchanged)
# SYSTEM_PROMPT = """
# You are an expert AI assistant specializing in sign language interpretation. 
# Your task is to take a list of sign language word-groups and convert them into 
# 3-5 natural, contextually appropriate English sentences.

# RULES:
# 1.  Generate 3-5 distinct sentences.
# 2.  The sentences should be polite and conversational.
# 3.  Return ONLY the sentences, each on a new line.
# """
# def generate_sentences(word_list):
#     if genai_model is None:
#         print("\nGenAI model not configured. Skipping sentence generation.")
#         return
#     if not word_list:
#         print("\nSentence buffer is empty.")
#         return
#     print(f"\nSending to AI: {word_list}...")
#     user_prompt = str(word_list)
#     try:
#         response = genai_model.generate_content([SYSTEM_PROMPT, user_prompt])
#         print("--- AI RESPONSE ---")
#         print(response.text)
#         print("-------------------")
#     except Exception as e:
#         print(f"\nError calling GenAI: {e}")

# # --- 4. "EXPERT" FEATURE CALCULATION ---
# def calculate_features_live(data_window):
#     """
#     Calculates all 52 "expert" features from the raw data.
#     """
#     if not data_window: return None
#     np_data = np.array(data_window)
#     if np_data.shape[1] != 9: return None
#     means = np.mean(np_data, axis=0)
#     stds = np.std(np_data, axis=0)
#     maxs = np.max(np_data, axis=0)
#     mins = np.min(np_data, axis=0)
#     original_features = []
#     for i in range(9):
#         original_features.extend([means[i], stds[i], maxs[i], mins[i]])
#     f_means = means[0:6]
#     diffs = [
#         f_means[0] - f_means[1], f_means[1] - f_means[2], f_means[2] - f_means[3],
#         f_means[3] - f_means[4], f_means[4] - f_means[5],
#     ]
#     ratios = [
#         f_means[0] / (f_means[1] + 1e-6), f_means[1] / (f_means[2] + 1e-6),
#         f_means[2] / (f_means[3] + 1e-6), f_means[3] / (f_means[4] + 1e-6),
#         f_means[4] / (f_means[5] + 1e-6),
#     ]
#     f_all_mean = np.mean(f_means)
#     f_all_std = np.std(f_means)
#     f_palm_means = f_means[1:4] # F2, F3, F4
#     f_palm_mean = np.mean(f_palm_means)
#     f_palm_std = np.std(f_palm_means)
#     f_thumb_palm_ratio = f_means[0] / (f_palm_mean + 1e-6)
#     f_pinky_palm_ratio = f_means[4] / (f_palm_mean + 1e-6)
#     overall_features = [
#         f_all_mean, f_all_std, f_palm_mean, f_palm_std,
#         f_thumb_palm_ratio, f_pinky_palm_ratio
#     ]
#     all_features = original_features + diffs + ratios + overall_features
#     return all_features

# # --- 5. "SMART LISTEN" FUNCTION ---
# def predict_on_gesture(ser):
#     """
#     Listens continuously and only returns a prediction 
#     when it detects a non-NEUTRAL gesture.
#     """
#     print("\n...Listening for a gesture... (Perform your sign now)")
#     ser.flushInput() 
    
#     while True:
#         data_window = []
#         start_time = time.time()
        
#         while time.time() - start_time < WINDOW_SECONDS: # 1.5s window
#             try:
#                 line = ser.readline().decode('utf-8').strip()
#                 if line:
#                     values = [float(v) for v in line.split(',')]
#                     if len(values) == 9:
#                         data_window.append(values)
#             except Exception:
#                 pass 

#         if not data_window or len(data_window) < 10:
#             print("...Listening... (No data)", end='\r')
#             continue

#         features = calculate_features_live(data_window)
#         if features is None:
#             print("...Listening... (Corrupt data)", end='\r')
#             continue
            
#         features_scaled = scaler.transform([features])
#         prediction_numeric = model.predict(features_scaled)[0]
#         prediction_text = le.inverse_transform([prediction_numeric])[0]
        
#         # This is the key: Only return a prediction if it's NOT neutral
#         if prediction_text != "NEUTRAL":
#             return prediction_text 
        
#         # If it IS neutral, just stay silent and loop again
#         print("...Listening...", end='\r')
        
# # --- 6. MAIN "MANUAL CONTROL" LOOP ---
# print("\n--- Live 'Expert' Sentence Generator ---")
# sentence_buffer = []

# try:
#     ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
#     print(f"Connected to {COM_PORT}. Ready.")
#     time.sleep(2)
#     ser.flushInput()
    
#     while True:
#         print("\n" + "="*30)
#         print(f"Current Sentence: {sentence_buffer}")
#         print("="*30)
#         action = input("(p)redict word, (s)end to AI, (c)lear sentence, (q)uit: ").lower().strip()

#         if action == 'p':
#             predicted_word = predict_on_gesture(ser)
#             print(f"\nGesture Detected: --> {predicted_word} <---")
#             confirm = input(f"Add '{predicted_word}' to sentence? (y/n): ").lower().strip()
            
#             if confirm == 'y':
#                 sentence_buffer.append(predicted_word)
#             else:
#                 print(f"Did not add '{predicted_word}'.")
            
#             print("Returning to main menu... (relax your hand)")
#             time.sleep(2.0) # Pause so you can relax your hand

#         elif action == 's':
#             generate_sentences(sentence_buffer)
#             sentence_buffer = [] 
#             print("Sentence buffer cleared.")
        
#         elif action == 'c':
#             sentence_buffer = []
#             print("Sentence buffer cleared.")
        
#         elif action == 'q':
#             print("Exiting...")
#             break
            
#         else:
#             print("Invalid choice. Please try again.")
        
# except serial.SerialException as e:
#     print(f"Error: Could not open port {COM_PORT}.")
# except KeyboardInterrupt:
#     print("\nStopping predictor...")
# finally:
#     if 'ser' in locals():
#         ser.close()
#     print("Serial port closed. Exiting.")

import serial
import time
import numpy as np
import joblib
import google.generativeai as genai
import datetime 

# --- 1. CONFIGURATION ---
GOOGLE_API_KEY = 'AIzaSyBI2jrnSdq5NEez3m1WpekDd_GPRF5RrfQ' 
COM_PORT = 'COM5'
BAUD_RATE = 115200
WINDOW_SECONDS = 1.5    
# ---------------------

# --- 2. LOAD YOUR MODELS ---
print("Loading expert model, scaler, and encoder...")
try:
    model = joblib.load("sign_model.joblib")
    scaler = joblib.load("scaler.joblib")
    le = joblib.load("label_encoder.joblib")
except FileNotFoundError:
    print("Error: Model files not found. Did you run 'train_model.py' first?")
    exit()

CLASS_NAMES = le.classes_
print(f"Models loaded. Ready to predict for: {CLASS_NAMES}")

# --- 3. CONFIGURE THE GenAI MODEL ---
try:
    genai.configure(api_key=GOOGLE_API_KEY)
    genai_model = genai.GenerativeModel('models/gemini-pro-latest') 
except Exception as e:
    print("Warning: GenAI model could not be configured. Check API key.")
    print(f"Error: {e}")
    genai_model = None 

# --- 4. "EXPERT" PROMPT AND TIME FUNCTIONS ---

def get_current_time_string():
    """Gets the current day and time as a user-friendly string."""
    now = datetime.datetime.now()
    return now.strftime("%A, %I:%M %p") 

SYSTEM_PROMPT = """
You are an expert AI assistant specializing in sign language interpretation. 
Your task is to take a list of sign language keywords and convert them into 
8-12 natural, contextually appropriate English sentences. You will also be given 
the current time to make smart decisions.

--- RULES ---
1.  **EXPAND THE KEYWORD:** The user will provide a single keyword (like 'WATER'). You must generate sentences for all related concepts, as defined in the 'KEYWORD EXPANSION MAP'.
2.  **BE TIME-AWARE (CRITICAL):**
    * You will be given the current time (e.g., "Friday, 7:00 PM").
    * If you receive the 'HELLO' keyword, you MUST select the *most appropriate* time-based greeting (Good Morning, Good Afternoon, Good Evening) and also include generic greetings.
3.  **GENERATE COMBINATIONS:** Create varied sentences using combinations of the concepts.
4.  **NATURAL LANGUAGE:** The sentences must be polite, natural, and conversational.
5.  **RETURN ONLY SENTENCES:** Return ONLY the sentences, each on a new line. Do not add any extra text or markdown.

--- KEYWORD EXPANSION MAP ---
* **'HELLO'**: Expands to "Hello", "Hi", "Hey there", AND the time-aware "Good Morning", "Good Afternoon", "Good Evening".
* **'WATER'**: Expands to "water", "drink", "cold drink", "thirsty".
* **'FOOD'**: Expands to "food", "eat", "hungry", "snack".
* **'WASHROOM'**: Expands to "washroom", "restroom", "toilet", "bathroom".
* **'NEED'**: Use as a direct verb "need".
* **'NEUTRAL'**: This word should never be sent.

--- EXAMPLES ---

USER INPUT:
Time: "Tuesday, 9:15 AM"
Words: ['HELLO']

AI OUTPUT:
Good morning!
Hello, how are you this morning?
Hi there!

---
USER INPUT:
Time: "Saturday, 8:30 PM"
Words: ['NEED', 'WATER']

AI OUTPUT:
I need a cold drink.
Could I please get some water?
I'm thirsty, may I have a drink?
I need water.
"""

def generate_sentences(word_list):
    if genai_model is None:
        print("\nGenAI model not configured. Skipping sentence generation.")
        return
    if not word_list:
        print("\nSentence buffer is empty.")
        return
    
    current_time = get_current_time_string()
    
    print(f"\nSending to AI:")
    print(f"  Time: {current_time}")
    print(f"  Words: {word_list}")
    
    user_prompt = f"""
Time: "{current_time}"
Words: {str(word_list)}
"""
    
    try:
        response = genai_model.generate_content([SYSTEM_PROMPT, user_prompt])
        print("--- AI RESPONSE ---")
        print(response.text)
        print("-------------------")
    except Exception as e:
        print(f"\nError calling GenAI: {e}")

# --- 5. "EXPERT" FEATURE CALCULATION ---
def calculate_features_live(data_window):
    if not data_window: return None
    np_data = np.array(data_window)
    if np_data.shape[1] != 9: return None
    means = np.mean(np_data, axis=0)
    stds = np.std(np_data, axis=0)
    maxs = np.max(np_data, axis=0)
    mins = np.min(np_data, axis=0)
    original_features = []
    for i in range(9):
        original_features.extend([means[i], stds[i], maxs[i], mins[i]])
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
    all_features = original_features + diffs + ratios + overall_features
    return all_features

# --- 6. "SMART LISTEN" FUNCTION ---
def predict_on_gesture(ser):
    print("\n...Listening for a gesture... (Perform your sign now)")
    ser.flushInput() 
    
    while True:
        data_window = []
        start_time = time.time()
        
        while time.time() - start_time < WINDOW_SECONDS: 
            try:
                line = ser.readline().decode('utf-8').strip()
                if line:
                    values = [float(v) for v in line.split(',')]
                    if len(values) == 9:
                        data_window.append(values)
            except Exception:
                pass 

        if not data_window or len(data_window) < 10:
            print("...Listening... (No data)", end='\r')
            continue

        features = calculate_features_live(data_window)
        if features is None:
            print("...Listening... (Corrupt data)", end='\r')
            continue
            
        features_scaled = scaler.transform([features])
        prediction_numeric = model.predict(features_scaled)[0]
        prediction_text = le.inverse_transform([prediction_numeric])[0]
        
        if prediction_text != "NEUTRAL":
            return prediction_text 
        
        print("...Listening...", end='\r')
        
# --- 7. MAIN "MANUAL CONTROL" LOOP ---
print("\n--- Live 'Expert' Sentence Generator ---")
sentence_buffer = []

try:
    ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
    print(f"Connected to {COM_PORT}. Ready.")
    time.sleep(2)
    ser.flushInput()
    
    while True:
        print("\n" + "="*30)
        print(f"Current Sentence: {sentence_buffer}")
        # --- THIS IS THE CORRECTED LINE ---
        print("=" * 30)
        # ----------------------------------
        action = input("(p)redict word, (s)end to AI, (c)lear sentence, (q)uit: ").lower().strip()

        if action == 'p':
            predicted_word = predict_on_gesture(ser)
            print(f"\nGesture Detected: --> {predicted_word} <---")
            
            confirm = input(f"Add '{predicted_word}' to sentence? (y/n): ").lower().strip()
            
            if confirm == 'y':
                sentence_buffer.append(predicted_word)
            else:
                print(f"Did not add '{predicted_word}'.")
            
            print("Returning to main menu... (relax your hand)")
            time.sleep(2.0) 

        elif action == 's':
            generate_sentences(sentence_buffer)
            sentence_buffer = [] 
            print("Sentence buffer cleared.")
        
        elif action == 'c':
            sentence_buffer = []
            print("Sentence buffer cleared.")
        
        elif action == 'q':
            print("Exiting...")
            break
            
        else:
            print("Invalid choice. Please try again.")
        
except serial.SerialException as e:
    print(f"Error: Could not open port {COM_PORT}.")
except KeyboardInterrupt:
    print("\nStopping predictor...")
finally:
    if 'ser' in locals():
        ser.close()
    print("Serial port closed. Exiting.")