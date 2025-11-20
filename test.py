import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import serial
import time
import numpy as np
import joblib
import google.generativeai as genai
import datetime 
import os                 
from dotenv import load_dotenv # <-- Load the safe .env file
import threading
import queue

# --- 1. CONFIGURATION ---

# --- Secure API Key Loading ---
load_dotenv() 
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") # <-- SAFER
if GOOGLE_API_KEY is None:
    print("Error: GOOGLE_API_KEY not found in .env file.")
    messagebox.showerror("Error", "GOOGLE_API_KEY not found in .env file.")
    exit()
# ----------------------------------

# --- Serial Port Configuration ---
COM_PORT = 'COM5'
BAUD_RATE = 115200
WINDOW_SECONDS = 1.5    
# ---------------------

# --- 2. LOAD YOUR MODELS ---
try:
    model = joblib.load("sign_model.joblib")
    scaler = joblib.load("scaler.joblib")
    le = joblib.load("label_encoder.joblib")
    CLASS_NAMES = le.classes_
    print(f"Models loaded. Ready to predict for: {CLASS_NAMES}")
except FileNotFoundError:
    print("Error: Model files not found. Did you run 'train_model.py' first?")
    messagebox.showerror("Error", "Model files (e.g., sign_model.joblib) not found. Please run train_model.py first.")
    exit()

# --- 3. CONFIGURE GenAI MODEL (GLOBAL) ---
try:
    genai.configure(api_key=GOOGLE_API_KEY)
    genai_model = genai.GenerativeModel('models/gemini-pro-latest') 
except Exception as e:
    print(f"Warning: GenAI model not configured: {e}")
    genai_model = None 

# --- 4. "EXPERT" PROMPT AND FEATURE CALCULATION ---
# (All this code is the same as before)
def get_current_time_string():
    now = datetime.datetime.now()
    return now.strftime("%A, %I:%M %p") 

SYSTEM_PROMPT = """
You are an expert AI assistant... [Your full prompt here]
...
""" # (Your full, correct prompt goes here)

def generate_sentences(word_list):
    if genai_model is None: return "\nGenAI model not configured."
    if not word_list: return "\nSentence buffer is empty."
    current_time = get_current_time_string()
    user_prompt = f"""
Time: "{current_time}"
Words: {str(word_list)}
"""
    try:
        response = genai_model.generate_content([SYSTEM_PROMPT, user_prompt])
        return response.text
    except Exception as e:
        return f"\nError calling GenAI: {e}"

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
    f_palm_means = f_means[1:4]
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
# -------------------------------------------------


# --- 5. "SMART LISTEN" FUNCTION (WITH THE FIX) ---
def predict_on_gesture(ser, prediction_queue):
    """
    Listens continuously and puts a non-NEUTRAL prediction into the queue.
    This runs in a separate thread.
    """
    try:
        ser.flushInput()
        while True:
            data_window = []
            start_time = time.time()
            
            while time.time() - start_time < WINDOW_SECONDS: 
                line = ser.readline().decode('utf-8').strip()
                if line:
                    values = [float(v) for v in line.split(',')]
                    if len(values) == 9:
                        data_window.append(values)

            if not data_window or len(data_window) < 10:
                continue

            features = calculate_features_live(data_window)
            if features is None:
                continue

            # --- THIS IS THE NEW "SOFTWARE OVERRIDE" FIX ---
            
            # We calculate the total movement (sum of gyro std deviations)
            # Features 25, 29, 33 are GyrX_std, GyrY_std, GyrZ_std
            # (Indexed from 0, so 25 is 26th item)
            total_movement = features[25] + features[29] + features[33]
            
            # We define a "stillness" threshold. 
            # (Based on your training data, NEUTRAL was ~1.73, and NEED was ~4.34)
            # We'll set the threshold in between.
            MOVEMENT_THRESHOLD = 3.0 
            
            if total_movement < MOVEMENT_THRESHOLD:
                prediction_text = "NEUTRAL" # Force the prediction to NEUTRAL
            else:
                # The movement is large enough, so we trust the model
                features_scaled = scaler.transform([features])
                prediction_numeric = model.predict(features_scaled)[0]
                prediction_text = le.inverse_transform([prediction_numeric])[0]
            # --- END OF FIX ---
            
            if prediction_text != "NEUTRAL":
                prediction_queue.put(prediction_text) # Put the word in the queue
                return # Stop this thread
            
    except serial.SerialException as e:
        print(f"Serial Error in prediction thread: {e}")
        prediction_queue.put("DISCONNECTED") # Signal an error
    except Exception as e:
        print(f"Error in prediction thread: {e}")
        prediction_queue.put("DISCONNECTED")

# --- 6. THE GUI APPLICATION CLASS ---
# (This section is identical to the previous script)
class SignLanguageApp:
    def __init__(self, root, ser):
        self.root = root
        self.root.title("Sign Language Translator")
        self.root.geometry("500x600")
        
        self.ser = ser # The active serial connection
        self.sentence_buffer = []
        
        # Queues for thread communication
        self.prediction_queue = queue.Queue()
        self.genai_queue = queue.Queue()

        # --- Configure Styles ---
        style = ttk.Style()
        style.configure("TButton", font=("Helvetica", 12), padding=10)
        style.configure("Large.TButton", font=("Helvetica", 14, "bold"), padding=12, background="#007bff", foreground="white")
        style.map("Large.TButton", background=[('active', '#0056b3')])
        style.configure("Status.TLabel", font=("Helvetica", 12, "italic"))
        style.configure("Buffer.TLabel", font=("Helvetica", 11))
        
        # --- Create Widgets ---
        self.create_widgets()
        
        # Start checking the queues
        self.check_prediction_queue()
        self.check_genai_queue()

    def create_widgets(self):
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 1. Prediction Area
        self.predict_frame = ttk.Frame(main_frame)
        self.predict_frame.pack(fill=tk.X)
        self.btn_predict = ttk.Button(self.predict_frame, text="🎤 Sign a Word", command=self.start_prediction_thread, style="Large.TButton")
        self.btn_predict.pack(fill=tk.X)
        self.lbl_status = ttk.Label(self.predict_frame, text="Press 'Sign a Word' to start", style="Status.TLabel", anchor="center")
        self.lbl_status.pack(pady=10, fill=tk.X)

        # 2. Confirmation Area (Initially hidden)
        self.confirm_frame = ttk.Frame(main_frame)
        self.lbl_confirm = ttk.Label(self.confirm_frame, text="Detected: HELLO", font=("Helvetica", 16, "bold"), anchor="center")
        self.btn_add = ttk.Button(self.confirm_frame, text="✅ Add to Sentence", command=self.add_to_sentence)
        self.btn_ignore = ttk.Button(self.confirm_frame, text="❌ Ignore", command=self.ignore_prediction)
        self.lbl_confirm.pack(pady=10)
        self.btn_add.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.btn_ignore.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=5)

        # 3. Current Sentence Area
        ttk.Separator(main_frame, orient='horizontal').pack(pady=15, fill=tk.X)
        ttk.Label(main_frame, text="Current Sentence:", font=("Helvetica", 12, "bold")).pack(anchor="w")
        self.lbl_buffer = ttk.Label(main_frame, text="[]", style="Buffer.TLabel", wraplength=450)
        self.lbl_buffer.pack(fill=tk.X, pady=5)
        self.btn_send_ai = ttk.Button(main_frame, text="🤖 Send to AI", command=self.start_genai_thread)
        self.btn_send_ai.pack(fill=tk.X, pady=5)
        self.btn_clear = ttk.Button(main_frame, text="🗑️ Clear Sentence", command=self.clear_sentence)
        self.btn_clear.pack(fill=tk.X, pady=5)

        # 4. AI Response Area
        ttk.Separator(main_frame, orient='horizontal').pack(pady=15, fill=tk.X)
        ttk.Label(main_frame, text="AI Response:", font=("Helvetica", 12, "bold")).pack(anchor="w")
        self.txt_response = scrolledtext.Text(main_frame, height=10, wrap=tk.WORD, state="disabled", font=("Helvetica", 10), relief=tk.SOLID, borderwidth=1)
        self.txt_response.pack(fill=tk.BOTH, expand=True, pady=5)

        # Hide confirm frame initially
        self.confirm_frame.pack_forget()


    def start_prediction_thread(self):
        self.btn_predict.config(state="disabled")
        self.lbl_status.config(text="...Listening for a gesture...")
        threading.Thread(target=predict_on_gesture, args=(self.ser, self.prediction_queue), daemon=True).start()

    def check_prediction_queue(self):
        try:
            predicted_word = self.prediction_queue.get_nowait()
            if predicted_word == "DISCONNECTED":
                messagebox.showerror("Connection Error", "Glove disconnected. Please restart the app.")
                self.root.quit()
            else:
                self.show_confirmation(predicted_word)
        except queue.Empty:
            pass 
        self.root.after(100, self.check_prediction_queue) 

    def show_confirmation(self, word):
        self.predicted_word = word 
        self.lbl_confirm.config(text=f"Detected: {word}")
        self.predict_frame.pack_forget() 
        self.confirm_frame.pack(fill=tk.X) 

    def add_to_sentence(self):
        self.sentence_buffer.append(self.predicted_word)
        self.lbl_buffer.config(text=str(self.sentence_buffer))
        self.reset_ui()

    def ignore_prediction(self):
        self.reset_ui()

    def reset_ui(self):
        self.confirm_frame.pack_forget()
        self.predict_frame.pack(fill=tk.X)
        self.lbl_status.config(text="Press 'Sign a Word' to start")
        self.btn_predict.config(state="normal")

    def clear_sentence(self):
        self.sentence_buffer = []
        self.lbl_buffer.config(text="[]")
        self.txt_response.config(state="normal")
        self.txt_response.delete(1.0, tk.END)
        self.txt_response.config(state="disabled")

    def start_genai_thread(self):
        if not self.sentence_buffer:
            messagebox.showwarning("Empty Sentence", "Cannot send an empty sentence to the AI.")
            return
            
        self.txt_response.config(state="normal")
        self.txt_response.delete(1.0, tk.END)
        self.txt_response.insert(tk.END, "Sending to AI... Please wait...")
        self.txt_response.config(state="disabled")
        self.btn_send_ai.config(state="disabled")
        
        buffer_copy = list(self.sentence_buffer)
        self.clear_sentence() 
        
        threading.Thread(target=self.run_genai_in_thread, args=(buffer_copy,), daemon=True).start()

    def run_genai_in_thread(self, word_list):
        response = generate_sentences(word_list)
        self.genai_queue.put(response)

    def check_genai_queue(self):
        try:
            ai_response = self.genai_queue.get_nowait()
            self.txt_response.config(state="normal")
            self.txt_response.delete(1.0, tk.END)
            self.txt_response.insert(tk.END, ai_response)
            self.txt_response.config(state="disabled")
            self.btn_send_ai.config(state="normal")
        except queue.Empty:
            pass
        self.root.after(100, self.check_genai_queue)

# --- 7. MAIN FUNCTION TO START EVERYTHING ---
def main():
    ser = None
    try:
        ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
        print(f"Connected to {COM_PORT}. Ready.")
        time.sleep(2)
        ser.flushInput()

    except serial.SerialException as e:
        print(f"\n--- FATAL ERROR ---")
        print(f"Could not open port {COM_PORT}.")
        print("1. Is your glove plugged into the USB port?")
        print("2. Did you check the COM port number in Device Manager?")
        messagebox.showerror("Connection Error", f"Could not open port {COM_PORT}.\nPlease check your glove connection and restart the app.")
        return
    except Exception as e:
        messagebox.showerror("Connection Error", f"An unknown error occurred: {e}")
        return

    # --- Now, start the GUI ---
    root = tk.Tk()
    app = SignLanguageApp(root, ser)
    
    def on_closing():
        if messagebox.askokcancel("Quit", "Do you want to quit?"):
            ser.close()
            root.destroy()
            
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()