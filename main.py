import tkinter as tk
from tkinter import font
import serial
import time
import numpy as np
import joblib
import google.generativeai as genai
import datetime
import pyttsx3  # For text-to-speech
import threading  # For non-blocking GUI
import queue      # For thread-safe communication

# --- 1. CONFIGURATION ---
# !!! IMPORTANT: FILL IN YOUR API KEY HERE !!!
GOOGLE_API_KEY = 'AIzaSyBI2jrnSdq5NEez3m1WpekDd_GPRF5RrfQ' 
COM_PORT = 'COM5'
BAUD_RATE = 115200
WINDOW_SECONDS = 1.5
# ---------------------

# --- 2. LOAD YOUR MODELS (Global) ---
print("Loading expert model, scaler, and encoder...")
try:
    model = joblib.load("sign_model.joblib")
    scaler = joblib.load("scaler.joblib")
    le = joblib.load("label_encoder.joblib")
    CLASS_NAMES = le.classes_
    print(f"Models loaded. Ready to predict for: {CLASS_NAMES}")
except FileNotFoundError:
    print("Error: Model files not found. Did you run 'train_model.py' first?")
    exit()
except Exception as e:
    print(f"Error loading models: {e}")
    exit()


# --- 3. CONFIGURE THE GenAI MODEL (Global) ---
genai_model = None
if GOOGLE_API_KEY:
    try:
        genai.configure(api_key=GOOGLE_API_KEY)
        # --- FIX: Using the correct, full model name ---
        genai_model = genai.GenerativeModel('models/gemini-pro-latest')
        print("GenAI model configured.")
    except Exception as e:
        print(f"Warning: GenAI model could not be configured. Check API key. Error: {e}")
else:
    print("Warning: GOOGLE_API_KEY is not set. AI sentence generation will be disabled.")

# --- 4. "EXPERT" PROMPT AND TIME FUNCTIONS (Global) ---
# --- FIX: These are now in the global scope, before the class ---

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

# --- 5. "EXPERT" FEATURE CALCULATION (Global) ---
def calculate_features_live(data_window):
    if not data_window: return None
    np_data = np.array(data_window)
    if np_data.shape[1] != 9: return None # Ensure 9 columns
    
    # Calculate statistics
    means = np.mean(np_data, axis=0)
    stds = np.std(np_data, axis=0)
    maxs = np.max(np_data, axis=0)
    mins = np.min(np_data, axis=0)
    
    # 1. Original 36 features (9 sensors * 4 stats)
    original_features = []
    for i in range(9):
        original_features.extend([means[i], stds[i], maxs[i], mins[i]])
    
    # 2. Finger-only features (first 6 sensors)
    f_means = means[0:6]
    
    # Differences between adjacent finger means
    diffs = [
        f_means[0] - f_means[1], f_means[1] - f_means[2], f_means[2] - f_means[3],
        f_means[3] - f_means[4], f_means[4] - f_means[5],
    ]
    
    # Ratios between adjacent finger means
    ratios = [
        f_means[0] / (f_means[1] + 1e-6), f_means[1] / (f_means[2] + 1e-6),
        f_means[2] / (f_means[3] + 1e-6), f_means[3] / (f_means[4] + 1e-6),
        f_means[4] / (f_means[5] + 1e-6),
    ]
    
    # 3. Overall finger statistics
    f_all_mean = np.mean(f_means)
    f_all_std = np.std(f_means)
    
    # 4. Palm-related features (assuming F2, F3, F4 are main palm)
    f_palm_means = f_means[1:4] # F2, F3, F4
    f_palm_mean = np.mean(f_palm_means)
    f_palm_std = np.std(f_palm_means)
    
    # Ratios to palm mean
    f_thumb_palm_ratio = f_means[0] / (f_palm_mean + 1e-6) # Thumb to palm
    f_pinky_palm_ratio = f_means[4] / (f_palm_mean + 1e-6) # Pinky to palm
    
    overall_features = [
        f_all_mean, f_all_std, f_palm_mean, f_palm_std,
        f_thumb_palm_ratio, f_pinky_palm_ratio
    ]
    
    # Combine all features
    all_features = original_features + diffs + ratios + overall_features
    return all_features

# --- 6. "SMART LISTEN" FUNCTION (Global, used by thread) ---
def predict_on_gesture(ser):
    """
    Listens on the serial port for a 1.5s window, calculates features,
    and returns a single predicted word (not "NEUTRAL").
    """
    ser.flushInput()
    
    while True: # Loop until a non-neutral sign is found
        data_window = []
        start_time = time.time()
        
        while time.time() - start_time < WINDOW_SECONDS:
            try:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if line:
                    values = [float(v) for v in line.split(',')]
                    if len(values) == 9:
                        data_window.append(values)
            except Exception:
                pass # Ignore corrupt/partial lines

        if not data_window or len(data_window) < 10: # Need at least 10 readings
            print("...Listening... (No/Not enough data)", end='\r')
            continue

        # --- FIX: Calls the global function ---
        features = calculate_features_live(data_window)
        if features is None:
            print("...Listening... (Corrupt data)", end='\r')
            continue
            
        try:
            features_scaled = scaler.transform([features])
            prediction_numeric = model.predict(features_scaled)[0]
            prediction_text = le.inverse_transform([prediction_numeric])[0]
            
            if prediction_text != "NEUTRAL":
                print(f"\nGesture Detected: {prediction_text}")
                return prediction_text # Return the valid prediction
            
            print("...Listening... (Neutral)", end='\r')
            
        except Exception as e:
            print(f"\nError during prediction: {e}")
            continue

# --- 7. NEW GUI APPLICATION CLASS ---
class SignLanguageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sign Language 'Expert' Generator")
        self.root.geometry("600x750")

        # --- Color & Font Scheme ---
        self.BG_COLOR = "#2E2E2E"
        self.TEXT_COLOR = "#F0F0F0"
        self.BTN_COLOR = "#007BFF"
        self.BTN_TEXT = "#FFFFFF"
        self.SECONDARY_BTN = "#555555"
        self.RED_BTN = "#D9534F"
        self.STATUS_COLOR = "#FFFFAA"
        
        self.root.configure(bg=self.BG_COLOR)
        
        # --- App State Variables ---
        self.sentence_buffer = []
        self.last_prediction = None
        self.is_predicting = False
        
        # --- Queues for Threading ---
        self.prediction_queue = queue.Queue() # For results from thread
        self.request_queue = queue.Queue()  # For telling the thread to start

        # --- Setup Components ---
        self.setup_tts()
        self.setup_serial()
        self.setup_gui()
        
        # --- Start Background Thread ---
        self.thread_running = True
        self.worker_thread = threading.Thread(target=self.serial_worker, daemon=True)
        self.worker_thread.start()
        
        # Start the GUI queue checker
        self.process_queue()
        
        # Set protocol for clean exit
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def setup_tts(self):
        """Initializes the Text-to-Speech engine."""
        try:
            self.tts_engine = pyttsx3.init()
            print("TTS Engine Initialized.")
        except Exception as e:
            print(f"Error initializing TTS: {e}")
            self.tts_engine = None

    def setup_serial(self):
        """Initializes the Serial connection."""
        try:
            self.ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
            print(f"Connected to {COM_PORT}.")
            time.sleep(2) # Wait for connection
            self.ser.flushInput()
        except serial.SerialException as e:
            print(f"Error: Could not open port {COM_PORT}. {e}")
            # Show error in GUI
            tk.Label(self.root, text=f"Error: Could not open {COM_PORT}.\nIs the glove connected?",
                     fg="red", bg=self.BG_COLOR, font=("Helvetica", 14)).pack(pady=50)
            self.ser = None

    def setup_gui(self):
        """Creates all the UI widgets."""
        
        # --- Define Fonts ---
        title_font = font.Font(family="Helvetica", size=18, weight="bold")
        status_font = font.Font(family="Helvetica", size=14)
        label_font = font.Font(family="Helvetica", size=12)
        btn_font = font.Font(family="Helvetica", size=12, weight="bold")

        # --- 1. Title ---
        tk.Label(self.root, text="Sign Language Assistant", font=title_font, 
                 bg=self.BG_COLOR, fg=self.TEXT_COLOR).pack(pady=15)

        # --- 2. Status Frame ---
        status_frame = tk.Frame(self.root, bg=self.BG_COLOR)
        status_frame.pack(fill="x", padx=20, pady=10)
        
        tk.Label(status_frame, text="LAST GESTURE:", font=label_font, 
                 bg=self.BG_COLOR, fg=self.TEXT_COLOR).pack(side="left")
        self.last_pred_label = tk.Label(status_frame, text="---", font=status_font, 
                                        bg=self.BG_COLOR, fg=self.STATUS_COLOR, width=20)
        self.last_pred_label.pack(side="left", padx=10)

        tk.Label(self.root, text="CURRENT SENTENCE:", font=label_font, 
                 bg=self.BG_COLOR, fg=self.TEXT_COLOR).pack(pady=(10,0))
        self.sentence_label = tk.Label(self.root, text="[]", font=status_font, 
                                       bg=self.SECONDARY_BTN, fg=self.TEXT_COLOR, 
                                       wraplength=550, height=2)
        self.sentence_label.pack(fill="x", padx=20, pady=5)

        # --- 3. Controls Frame ---
        controls_frame = tk.Frame(self.root, bg=self.BG_COLOR)
        controls_frame.pack(pady=20)
        
        self.predict_btn = tk.Button(controls_frame, text="Detect Gesture", 
                                     font=btn_font, bg=self.BTN_COLOR, fg=self.BTN_TEXT,
                                     width=18, command=self.start_prediction)
        self.predict_btn.grid(row=0, column=0, padx=5, pady=5, sticky="ew")

        self.add_btn = tk.Button(controls_frame, text="Add to Sentence", 
                                 font=btn_font, bg=self.SECONDARY_BTN, fg=self.BTN_TEXT,
                                 width=18, command=self.add_to_sentence, state="disabled")
        self.add_btn.grid(row=0, column=1, padx=5, pady=5, sticky="ew")
        
        self.generate_btn = tk.Button(controls_frame, text="Generate Sentences (AI)", 
                                      font=btn_font, bg=self.BTN_COLOR, fg=self.BTN_TEXT,
                                      width=37, command=self.generate_gui_sentences)
        self.generate_btn.grid(row=1, column=0, columnspan=2, padx=5, pady=5, sticky="ew")

        self.clear_btn = tk.Button(controls_frame, text="Clear Sentence", 
                                   font=btn_font, bg=self.RED_BTN, fg=self.BTN_TEXT,
                                   width=37, command=self.clear_sentence)
        self.clear_btn.grid(row=2, column=0, columnspan=2, padx=5, pady=5, sticky="ew")

        # --- 4. AI Output Frame (for dynamic buttons) ---
        tk.Label(self.root, text="AI Generated Sentences:", font=label_font, 
                 bg=self.BG_COLOR, fg=self.TEXT_COLOR).pack(pady=(10,5))
        
        self.output_frame = tk.Frame(self.root, bg=self.SECONDARY_BTN)
        self.output_frame.pack(fill="both", expand=True, padx=20, pady=10)

    # --- GUI Action Functions ---

    def start_prediction(self):
        """Tells the worker thread to start listening for a gesture."""
        if not self.ser:
            self.last_pred_label.config(text="Serial Port Error!")
            return
            
        if not self.is_predicting:
            self.is_predicting = True
            self.last_pred_label.config(text="...LISTENING...", fg="#FFA500")
            self.predict_btn.config(text="Listening...", state="disabled", bg=self.SECONDARY_BTN)
            self.add_btn.config(state="disabled")
            self.request_queue.put("PREDICT") # Signal the thread

    def add_to_sentence(self):
        """Adds the last predicted word to the sentence buffer."""
        if self.last_prediction:
            self.sentence_buffer.append(self.last_prediction)
            self.sentence_label.config(text=str(self.sentence_buffer))
            self.last_prediction = None
            self.last_pred_label.config(text="---", fg=self.STATUS_COLOR)
            self.add_btn.config(state="disabled")
    
    def clear_sentence(self):
        """Clears the buffer and GUI labels."""
        self.sentence_buffer = []
        self.last_prediction = None
        self.sentence_label.config(text="[]")
        self.last_pred_label.config(text="---", fg=self.STATUS_COLOR)
        self.add_btn.config(state="disabled")
        # Clear dynamic buttons
        for widget in self.output_frame.winfo_children():
            widget.destroy()

    def generate_gui_sentences(self):
        """Sends the buffer to GenAI and displays the results as buttons."""
        if genai_model is None:
            self.speak_text("Error: Generative AI model is not configured.")
            return
        if not self.sentence_buffer:
            self.speak_text("Sentence buffer is empty. Please add words first.")
            return

        # Clear old buttons
        for widget in self.output_frame.winfo_children():
            widget.destroy()

        # --- FIX: Calls the global function ---
        current_time = get_current_time_string()
        user_prompt = f"Time: \"{current_time}\"\nWords: {str(self.sentence_buffer)}"
        
        print(f"\nSending to AI:\n  Time: {current_time}\n  Words: {self.sentence_buffer}")
        
        try:
            # Show a loading message
            loading_label = tk.Label(self.output_frame, text="...Generating sentences...",
                                     font=("Helvetica", 12), bg=self.SECONDARY_BTN, fg=self.TEXT_COLOR)
            loading_label.pack(pady=10)
            self.root.update_idletasks() # Force GUI to update

            # --- FIX: Calls the global SYSTEM_PROMPT variable ---
            response = genai_model.generate_content([SYSTEM_PROMPT, user_prompt])
            sentences = response.text.strip().split('\n')
            
            print("--- AI RESPONSE ---")
            print(response.text)
            print("-------------------")
            
            # Clear loading message
            loading_label.destroy()
            
            # Create a new button for each sentence
            for sentence in sentences:
                if sentence.strip(): # Ensure not an empty line
                    # We use a lambda with a default argument 's=sentence'
                    # to "capture" the current value of 'sentence'
                    speak_command = lambda s=sentence: self.speak_text(s)
                    
                    btn = tk.Button(self.output_frame, text=sentence,
                                    command=speak_command,
                                    font=("Helvetica", 12),
                                    bg=self.BTN_COLOR, fg=self.BTN_TEXT,
                                    wraplength=500, justify="left")
                    btn.pack(fill="x", padx=10, pady=4)
            
            # Clear the buffer after successful generation
            self.sentence_buffer = []
            self.sentence_label.config(text="[]")

        except Exception as e:
            print(f"\nError calling GenAI: {e}")
            self.speak_text("An error occurred while calling the AI.")
            tk.Label(self.output_frame, text=f"Error calling AI: {e}",
                     font=("Helvetica", 12), bg=self.SECONDARY_BTN, fg=self.RED_BTN).pack(pady=10)


    def speak_text(self, text):
        """Uses the TTS engine to speak the given text."""
        if self.tts_engine:
            print(f"Speaking: {text}")
            try:
                # Run in a separate thread to avoid blocking GUI
                threading.Thread(target=self._run_tts, args=(text,), daemon=True).start()
            except Exception as e:
                print(f"TTS Error: {e}")
        else:
            print(f"TTS Disabled. Would speak: {text}")

    def _run_tts(self, text):
        """Internal function to run TTS engine."""
        try:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
        except Exception as e:
            print(f"runAndWait error: {e}")

    # --- Threading Functions ---

    def serial_worker(self):
        """
        The background thread. Waits for a "PREDICT" signal,
        runs the blocking 'predict_on_gesture' function,
        and puts the result in the 'prediction_queue'.
        """
        while self.thread_running:
            try:
                # Wait for a request from the main GUI thread
                task = self.request_queue.get() 
                
                if task == "PREDICT" and self.ser:
                    # This is a BLOCKING call.
                    # It's safe because it's in a separate thread.
                    # --- FIX: Calls the global function ---
                    predicted_word = predict_on_gesture(self.ser)
                    
                    # Send the result back to the main thread
                    self.prediction_queue.put(predicted_word)
            except Exception as e:
                if self.thread_running:
                    print(f"Error in serial_worker: {e}")
                    self.prediction_queue.put(None) # Send a failure signal
            time.sleep(0.1) # Small sleep to prevent CPU hogging
            
    def process_queue(self):
        """
        Runs on the main GUI thread. Checks the 'prediction_queue'
        for results from the worker thread and updates the GUI.
        """
        try:
            while not self.prediction_queue.empty():
                predicted_word = self.prediction_queue.get()
                
                self.is_predicting = False
                self.predict_btn.config(text="Detect Gesture", state="normal", bg=self.BTN_COLOR)
                
                if predicted_word:
                    self.last_prediction = predicted_word
                    self.last_pred_label.config(text=f"{predicted_word}", fg=self.STATUS_COLOR)
                    self.add_btn.config(state="normal", bg=self.BTN_COLOR)
                else:
                    self.last_pred_label.config(text="Prediction Failed", fg=self.RED_BTN)

        finally:
            # Keep checking the queue every 100ms
            self.root.after(100, self.process_queue)

    def on_closing(self):
        """Called when the user closes the window."""
        print("Closing application...")
        self.thread_running = False # Signal thread to stop
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("Serial port closed.")
        self.root.destroy() # Close the GUI


# --- 8. RUN THE APPLICATION ---
if __name__ == "__main__":
    root = tk.Tk()
    app = SignLanguageApp(root)
    root.mainloop()