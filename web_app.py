# # from fastapi import FastAPI, WebSocket, WebSocketDisconnect
# # from fastapi.responses import HTMLResponse
# # import joblib
# # import numpy as np
# # import time
# # import datetime
# # import google.generativeai as genai
# # import os
# # import threading
# # import queue
# # import serial
# # from dotenv import load_dotenv
# # import json

# # # --- 0. INITIALIZATION & CONFIGURATION ---

# # # Load environment variables for security
# # load_dotenv()
# # GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# # # --- Model Loading ---
# # try:
# #     model = joblib.load("sign_model.joblib")
# #     scaler = joblib.load("scaler.joblib")
# #     le = joblib.load("label_encoder.joblib")
# #     print("ML Models loaded.")
# # except FileNotFoundError:
# #     print("FATAL: ML Models not found. Run train_model.py first.")
# #     exit()

# # # --- Serial Port Setup (Global Connection) ---
# # COM_PORT = 'COM5'
# # BAUD_RATE = 115200
# # WINDOW_SECONDS = 1.5
# # try:
# #     ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
# #     print(f"SUCCESS: Connected to Serial Port {COM_PORT}.")
# #     ser.flushInput()
# # except serial.SerialException as e:
# #     print(f"FATAL: Could not open port {COM_PORT}. Check device connection.")
# #     ser = None

# # # --- GenAI Setup ---
# # try:
# #     genai.configure(api_key=GOOGLE_API_KEY)
# #     genai_model = genai.GenerativeModel('models/gemini-pro-latest') 
# # except Exception as e:
# #     print(f"GenAI model failed to configure: {e}")
# #     genai_model = None

# # # --- GLOBAL QUEUES for Real-Time Prediction ---
# # prediction_queue = queue.Queue()

# # app = FastAPI()

# # # --- 1. EXPERT FEATURE CALCULATION (Same as your model logic) ---

# # def calculate_features_live(data_window):
# #     # This is your full 52-feature logic
# #     if not data_window: return None
# #     np_data = np.array(data_window)
# #     if np_data.shape[1] != 9: return None
# #     means = np.mean(np_data, axis=0)
# #     stds = np.std(np_data, axis=0)
# #     # ... [Full 52-feature logic here, simplified for display] ...
    
# #     # We only need means and stds for the prediction and the override logic
    
# #     original_features = []
# #     for i in range(9):
# #         original_features.extend([means[i], stds[i], np.max(np_data, axis=0)[i], np.min(np_data, axis=0)[i]])
    
# #     f_means = means[0:6]
# #     # Calculate essential relational features (ratios, diffs, overall means)
# #     # This is crucial for the model to work correctly
# #     diffs = [f_means[0] - f_means[1], f_means[1] - f_means[2], f_means[2] - f_means[3], f_means[3] - f_means[4], f_means[4] - f_means[5]]
# #     ratios = [f_means[0] / (f_means[1] + 1e-6), f_means[1] / (f_means[2] + 1e-6), f_means[2] / (f_means[3] + 1e-6), f_means[3] / (f_means[4] + 1e-6), f_means[4] / (f_means[5] + 1e-6)]
# #     f_all_mean = np.mean(f_means)
# #     f_all_std = np.std(f_means)
# #     f_palm_means = f_means[1:4]
# #     f_palm_mean = np.mean(f_palm_means)
# #     f_thumb_palm_ratio = f_means[0] / (f_palm_mean + 1e-6)
# #     f_pinky_palm_ratio = f_means[4] / (f_palm_mean + 1e-6)
# #     overall_features = [f_all_mean, f_all_std, f_palm_mean, np.std(f_palm_means), f_thumb_palm_ratio, f_pinky_palm_ratio]

# #     all_features = original_features + diffs + ratios + overall_features
    
# #     # Return the full 52 features AND the necessary debug info
# #     return all_features, stds

# # # --- 2. THE BACKGROUND PREDICTION THREAD ---

# # # def run_prediction_thread():
# # #     """Reads serial data and places predicted words into the queue."""
# # #     if not ser or not ser.is_open:
# # #         prediction_queue.put({"status": "ERROR", "word": "Glove Disconnected"})
# # #         return

# # #     while True:
# # #         data_window = []
# # #         start_time = time.time()
        
# # #         try:
# # #             ser.flushInput()
# # #             while time.time() - start_time < WINDOW_SECONDS:
# # #                 line = ser.readline().decode('utf-8').strip()
# # #                 if line:
# # #                     values = [float(v) for v in line.split(',')]
# # #                     if len(values) == 9:
# # #                         data_window.append(values)
# # #         except serial.SerialException:
# # #             prediction_queue.put({"status": "ERROR", "word": "Glove Disconnected"})
# # #             return # Exit thread on disconnection

# # #         if not data_window or len(data_window) < 10:
# # #             continue

# # #         result = calculate_features_live(data_window)
# # #         if result is None:
# # #             continue

# # #         features, stds = result
        
# # #         # --- THE FINAL, CRITICAL SOFTWARE PATCH ---
# # #         # Gyroscope STD values are the last three elements of the stds array (indices 6, 7, 8)
# # #         total_movement = stds[6] + stds[7] + stds[8]
        
# # #         # The threshold is set based on your previous data analysis
# # #         # NEUTRAL movement was ~1.73; NEED/WATER were ~4.34
# # #         MOVEMENT_THRESHOLD = 3.0 
        
# # #         if total_movement < MOVEMENT_THRESHOLD:
# # #             predicted_word = "NEUTRAL" # Force prediction to NEUTRAL
# # #         else:
# # #             # Trust the ML model for all moving signs
# # #             features_scaled = scaler.transform([features])
# # #             prediction_numeric = model.predict(features_scaled)[0]
# # #             predicted_word = le.inverse_transform([prediction_numeric])[0]

# # #         # Only send non-NEUTRAL predictions to the UI
# # #         if predicted_word != "NEUTRAL":
# # #             prediction_queue.put({"status": "PREDICTED", "word": predicted_word})
# # #             time.sleep(2.0) # Debounce: Prevent rapid repeat predictions

# # # --- 2. THE BACKGROUND PREDICTION THREAD (FINAL ROBUST FIX) ---

# # def run_prediction_thread():
# #     """Reads serial data and places predicted words into the queue."""
# #     if not ser or not ser.is_open:
# #         prediction_queue.put({"status": "ERROR", "word": "Glove Disconnected"})
# #         return
    
# #     # --- FINAL ROBUST FIX: Clear startup messages and wait ---
# #     # We clear the buffer and wait 5 seconds for all startup/reloading messages to pass
# #     print("Waiting 5 seconds to clear ALL ESP32 startup/reload messages...")
# #     try:
# #         ser.read_all() # Clear anything currently in the buffer
# #         time.sleep(5)  # Wait for the ESP32 to finish printing its gibberish
# #         ser.flushInput() # Clear the buffer one last time
# #     except serial.SerialException:
# #         prediction_queue.put({"status": "ERROR", "word": "Glove Disconnected"})
# #         return
# #     # --- END FIX ---
    
# #     while True:
# #         data_window = []
# #         start_time = time.time()
        
# #         try:
# #             ser.flushInput()
# #             while time.time() - start_time < WINDOW_SECONDS:
# #                 line = ser.readline().decode('utf-8').strip()
                
# #                 # --- CRITICAL SAFETY CHECK ---
# #                 if ',' in line:
# #                     try:
# #                         # Attempt to convert to float only after a strict check
# #                         values = [float(v) for v in line.split(',')]
# #                         if len(values) == 9:
# #                             data_window.append(values)
# #                         # If the line splits correctly but has the wrong length, it's ignored
# #                     except ValueError:
# #                         # If the split values cannot be converted to float (it's junk text like 'ets Jul...'),
# #                         # the line is ignored, and the loop continues safely.
# #                         pass
                
# #         except serial.SerialException:
# #             prediction_queue.put({"status": "ERROR", "word": "Glove Disconnected"})
# #             return # Exit thread on disconnection
# #         except Exception:
# #             continue 

# #         if not data_window or len(data_window) < 10:
# #             continue

# #         # --- The rest of the prediction logic remains the same ---
# #         result = calculate_features_live(data_window)
# #         if result is None:
# #             continue

# #         features, stds = result
        
# #         # Software Override Patch: Force NEUTRAL if movement is too low
# #         total_movement = stds[6] + stds[7] + stds[8]
# #         MOVEMENT_THRESHOLD = 3.0 
        
# #         if total_movement < MOVEMENT_THRESHOLD:
# #             predicted_word = "NEUTRAL"
# #         else:
# #             features_scaled = scaler.transform([features])
# #             prediction_numeric = model.predict(features_scaled)[0]
# #             predicted_word = le.inverse_transform([prediction_numeric])[0]

# #         if predicted_word != "NEUTRAL":
# #             prediction_queue.put({"status": "PREDICTED", "word": predicted_word})
# #             time.sleep(2.0)
# # # -------------------------------------------------

# # # --- 3. FASTAPI ENDPOINTS ---

# # # Start the prediction thread immediately
# # threading.Thread(target=run_prediction_thread, daemon=True).start()

# # @app.get("/api/predict-queue")
# # async def get_prediction_from_queue():
# #     """Pulls the latest prediction from the queue for the UI."""
# #     try:
# #         data = prediction_queue.get_nowait()
# #         return data
# #     except queue.Empty:
# #         return {"status": "WAITING"}

# # @app.post("/api/generate-sentence")
# # async def generate_sentence_api(word_list: list):
# #     """API endpoint to generate the final sentence (GenAI)."""
# #     if genai_model is None:
# #         return {"error": "GenAI not configured."}, 500
    
# #     current_time = datetime.datetime.now().strftime("%A, %I:%M %p")
    
# #     user_prompt = f"""
# # Time: "{current_time}"
# # Words: {str(word_list)}
# # """
# #     try:
# #         response = genai_model.generate_content([SYSTEM_PROMPT, user_prompt])
# #         return {"sentence": response.text}
# #     except Exception as e:
# #         return {"error": f"GenAI API call failed: {e}"}, 500

# # # --- 4. WEB INTERFACE (FRONTEND HTML/JS) ---

# # html_content = """
# # <!DOCTYPE html>
# # <html>
# # <head>
# #     <title>Sign Language Translator</title>
# #     <style>
# #         body { font-family: 'Arial', sans-serif; background-color: #f4f7f9; color: #333; margin: 0; padding: 20px; }
# #         .container { max-width: 600px; margin: auto; background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); }
# #         h1 { text-align: center; color: #007bff; margin-bottom: 20px; }
# #         .status { text-align: center; font-weight: bold; margin-bottom: 20px; padding: 10px; border-radius: 6px; }
# #         .connected { background: #d4edda; color: #155724; }
# #         .listening { background: #ffc10733; color: #856404; }
# #         .error { background: #f8d7da; color: #721c24; }
        
# #         .confirmation { background: #e2f0fb; padding: 20px; border-radius: 8px; text-align: center; margin-bottom: 20px; }
# #         .detected-word { font-size: 32px; color: #28a745; font-weight: bold; margin-top: 10px; margin-bottom: 20px; }
        
# #         .button-group { display: flex; justify-content: space-between; margin-bottom: 20px; }
# #         .button-group button { flex-grow: 1; margin: 0 5px; padding: 12px; font-size: 16px; border: none; border-radius: 8px; cursor: pointer; transition: background-color 0.3s; color: white; }
        
# #         .add-btn { background-color: #28a745; }
# #         .add-btn:hover { background-color: #1e7e34; }
# #         .ignore-btn { background-color: #dc3545; }
# #         .ignore-btn:hover { background-color: #bd2130; }
# #         .send-btn { background-color: #007bff; }
# #         .send-btn:hover { background-color: #0056b3; }
# #         .clear-btn { background-color: #6c757d; }
# #         .clear-btn:hover { background-color: #5a6268; }

# #         .buffer { font-size: 16px; color: #007bff; margin-top: 10px; padding: 10px; border: 1px dashed #007bff44; border-radius: 5px; min-height: 20px; }
# #         .output-box { border: 1px solid #ddd; padding: 15px; border-radius: 8px; background: #f9f9f9; min-height: 100px; white-space: pre-wrap; margin-top: 15px; font-size: 14px; }
# #     </style>
# # </head>
# # <body>
# #     <div class="container">
# #         <h1>Sign Language Web Translator</h1>
# #         <div id="connection-status" class="status listening">Connecting to Glove (COM5)...</div>
        
# #         <div id="confirmation-view" class="confirmation" style="display:none;">
# #             <p>Gesture Detected:</p>
# #             <div id="detected-word" class="detected-word"></div>
# #             <div class="button-group">
# #                 <button class="add-btn" onclick="confirmWord(true)">✅ Add to Sentence</button>
# #                 <button class="ignore-btn" onclick="confirmWord(false)">❌ Ignore</button>
# #             </div>
# #         </div>
        
# #         <div id="listen-view" style="display:block;">
# #             <div class="status listening">Awaiting a Sign...</div>
# #             <div class="data-stream-display">Performing the sign will automatically detect the word.</div>
# #         </div>

# #         <h2>Sentence Buffer</h2>
# #         <div id="sentence-buffer" class="buffer">[]</div>
        
# #         <div class="button-group">
# #             <button class="send-btn" id="send-btn" onclick="sendToAI()">🤖 Send to AI</button>
# #             <button class="clear-btn" onclick="clearBuffer()">🗑️ Clear</button>
# #         </div>

# #         <h2>AI Generated Sentence</h2>
# #         <div id="ai-response" class="output-box"></div>
# #     </div>

# #     <script>
# #         let sentenceBuffer = [];
# #         let currentPrediction = null;
# #         let predictionInterval;

# #         // --- UI Update Functions ---
# #         function updateStatus(text, type) {
# #             const statusDiv = document.getElementById('connection-status');
# #             statusDiv.innerText = text;
# #             statusDiv.className = 'status ' + type;
# #         }

# #         function updateBuffer() {
# #             document.getElementById('sentence-buffer').innerText = "[" + sentenceBuffer.join(', ') + "]";
# #         }

# #         function showConfirmation(word) {
# #             currentPrediction = word;
# #             document.getElementById('detected-word').innerText = word;
# #             document.getElementById('listen-view').style.display = 'none';
# #             document.getElementById('confirmation-view').style.display = 'block';
# #             clearInterval(predictionInterval); // Stop checking the queue when confirmation is shown
# #             updateStatus("Action Required", 'listening');
# #         }

# #         function resetToListen() {
# #             currentPrediction = null;
# #             document.getElementById('confirmation-view').style.display = 'none';
# #             document.getElementById('listen-view').style.display = 'block';
# #             updateStatus("✅ Connected & Listening...", 'connected');
# #             startPredictionPolling(); // Restart the check
# #         }

# #         // --- Core Action Functions ---
# #         function confirmWord(add) {
# #             if (add && currentPrediction) {
# #                 sentenceBuffer.push(currentPrediction);
# #                 updateBuffer();
# #             }
# #             document.getElementById('ai-response').innerText = "";
# #             resetToListen();
# #         }

# #         function clearBuffer() {
# #             sentenceBuffer = [];
# #             updateBuffer();
# #             document.getElementById('ai-response').innerText = "Buffer Cleared.";
# #         }

# #         function sendToAI() {
# #             if (sentenceBuffer.length === 0) {
# #                 document.getElementById('ai-response').innerText = "Buffer is empty!";
# #                 return;
# #             }
            
# #             document.getElementById('ai-response').innerText = "Generating sentence with AI... Please wait...";
# #             document.getElementById('send-btn').disabled = true;

# #             fetch('/api/generate-sentence', {
# #                 method: 'POST',
# #                 headers: { 'Content-Type': 'application/json' },
# #                 body: JSON.stringify(sentenceBuffer) 
# #             })
# #             .then(response => response.json())
# #             .then(data => {
# #                 document.getElementById('send-btn').disabled = false;
# #                 if (data.error) {
# #                     document.getElementById('ai-response').innerText = "ERROR: " + data.error;
# #                 } else {
# #                     document.getElementById('ai-response').innerText = data.sentence;
# #                 }
# #             })
# #             .catch(error => {
# #                 document.getElementById('send-btn').disabled = false;
# #                 document.getElementById('ai-response').innerText = "Network Error: Could not reach backend.";
# #                 console.error('Fetch error:', error);
# #             });
            
# #             sentenceBuffer = []; // Clear buffer after sending
# #             updateBuffer();
# #         }
        
# #         // --- Prediction Polling ---
# #         function startPredictionPolling() {
# #             if (predictionInterval) {
# #                 clearInterval(predictionInterval);
# #             }
# #             predictionInterval = setInterval(checkPredictionQueue, 200); // Check every 200ms
# #         }

# #         function checkPredictionQueue() {
# #             fetch('/api/predict-queue')
# #                 .then(response => response.json())
# #                 .then(data => {
# #                     if (data.status === "PREDICTED") {
# #                         // A word has been successfully predicted!
# #                         showConfirmation(data.word);
# #                     } else if (data.status === "ERROR") {
# #                         updateStatus("❌ GLOVE DISCONNECTED", 'error');
# #                         clearInterval(predictionInterval);
# #                         alert("Glove has disconnected from COM5. Please restart the application.");
# #                     }
# #                 })
# #                 .catch(error => {
# #                     console.error('Polling error:', error);
# #                     updateStatus("❌ BACKEND ERROR", 'error');
# #                 });
# #         }
        
# #         // --- Start App ---
# #         window.onload = () => {
# #             // Check if backend connection succeeded (COM5 connected)
# #             if ("{{'FATAL' if ser is None else 'OK'}}" === 'FATAL') {
# #                 updateStatus("FATAL: Cannot open COM5. Check cable/port.", 'error');
# #             } else {
# #                 updateStatus("✅ Connected & Listening...", 'connected');
# #                 startPredictionPolling();
# #             }
# #         };

# #     </script>
# # </body>
# # </html>
# # """

# # @app.get("/", response_class=HTMLResponse)
# # async def get_html():
# #     global ser # Pass ser variable to be accessible in the HTML logic
# #     return HTMLResponse(content=html_content, status_code=200)

# import serial
# import time
# import numpy as np
# import joblib
# import google.generativeai as genai
# import datetime 
# import os                 
# from dotenv import load_dotenv
# import threading
# import queue
# from fastapi import FastAPI
# from fastapi.responses import HTMLResponse
# import json

# # --- 0. INITIALIZATION & CONFIGURATION ---

# # Load environment variables for security
# load_dotenv()
# GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# if GOOGLE_API_KEY is None:
#     print("Error: GOOGLE_API_KEY not found in .env file.")
#     exit()

# # --- Model Loading (Global) ---
# try:
#     model = joblib.load("sign_model.joblib")
#     scaler = joblib.load("scaler.joblib")
#     le = joblib.load("label_encoder.joblib")
#     print("ML Models loaded.")
# except FileNotFoundError:
#     print("FATAL: ML Models not found. Run train_model.py first.")
#     exit()

# # --- Serial Port Setup (Global Connection) ---
# COM_PORT = 'COM5'
# BAUD_RATE = 115200
# WINDOW_SECONDS = 1.5
# ser = None
# try:
#     ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
#     print(f"SUCCESS: Connected to Serial Port {COM_PORT}. Starting prediction thread.")
#     ser.flushInput()
# except serial.SerialException as e:
#     print(f"FATAL: Could not open port {COM_PORT}. Check device connection.")
#     ser = None

# # --- GenAI Setup (Global) ---
# try:
#     genai.configure(api_key=GOOGLE_API_KEY)
#     genai_model = genai.GenerativeModel('models/gemini-pro-latest') 
# except Exception as e:
#     print(f"GenAI model failed to configure: {e}")
#     genai_model = None

# # --- GLOBAL QUEUES for Real-Time Prediction ---
# prediction_queue = queue.Queue()

# app = FastAPI()

# # --- 1. EXPERT FEATURE CALCULATION ---
# def calculate_features_live(data_window):
#     # This is your full 52-feature logic
#     if not data_window: return None
#     np_data = np.array(data_window)
#     if np_data.shape[1] != 9: return None
#     means = np.mean(np_data, axis=0)
#     stds = np.std(np_data, axis=0)
    
#     original_features = []
#     for i in range(9):
#         original_features.extend([means[i], stds[i], np.max(np_data, axis=0)[i], np.min(np_data, axis=0)[i]])
    
#     f_means = means[0:6]
#     diffs = [f_means[0] - f_means[1], f_means[1] - f_means[2], f_means[2] - f_means[3], f_means[3] - f_means[4], f_means[4] - f_means[5]]
#     ratios = [f_means[0] / (f_means[1] + 1e-6), f_means[1] / (f_means[2] + 1e-6), f_means[2] / (f_means[3] + 1e-6), f_means[3] / (f_means[4] + 1e-6), f_means[4] / (f_means[5] + 1e-6)]
#     f_all_mean = np.mean(f_means)
#     f_all_std = np.std(f_means)
#     f_palm_means = f_means[1:4]
#     f_palm_mean = np.mean(f_palm_means)
#     f_thumb_palm_ratio = f_means[0] / (f_palm_mean + 1e-6)
#     f_pinky_palm_ratio = f_means[4] / (f_palm_mean + 1e-6)
#     overall_features = [f_all_mean, f_all_std, f_palm_mean, np.std(f_palm_means), f_thumb_palm_ratio, f_pinky_palm_ratio]
#     all_features = original_features + diffs + ratios + overall_features
    
#     return all_features, stds

# # --- 2. THE BACKGROUND PREDICTION THREAD ---
# # (This remains unchanged from the previous robust fix)
# def run_prediction_thread():
#     if not ser or not ser.is_open:
#         prediction_queue.put({"status": "ERROR", "word": "Glove Disconnected"})
#         return
    
#     print("Waiting for stable sensor data stream...")
#     try:
#         ser.read_all()
#         time.sleep(5) 
#         while True:
#             line = ser.readline().decode('utf-8').strip()
#             if ',' in line:
#                 print("Data stream started. Beginning prediction.")
#                 break
#     except serial.SerialException:
#         prediction_queue.put({"status": "ERROR", "word": "Glove Disconnected"})
#         return

#     while True:
#         data_window = []
#         start_time = time.time()
        
#         try:
#             while time.time() - start_time < WINDOW_SECONDS:
#                 line = ser.readline().decode('utf-8').strip()
                
#                 if ',' in line:
#                     try:
#                         values = [float(v) for v in line.split(',')]
#                         if len(values) == 9:
#                             data_window.append(values)
#                     except ValueError:
#                         pass
#         except serial.SerialException:
#             prediction_queue.put({"status": "ERROR", "word": "Glove Disconnected"})
#             return 

#         if not data_window or len(data_window) < 10:
#             continue

#         result = calculate_features_live(data_window)
#         if result is None:
#             continue

#         features, stds = result
        
#         # Software Override Patch: Force NEUTRAL if movement is too low
#         total_movement = stds[6] + stds[7] + stds[8]
#         MOVEMENT_THRESHOLD = 3.0 
        
#         if total_movement < MOVEMENT_THRESHOLD:
#             predicted_word = "NEUTRAL"
#         else:
#             features_scaled = scaler.transform([features])
#             prediction_numeric = model.predict(features_scaled)[0]
#             predicted_word = le.inverse_transform([prediction_numeric])[0]

#         if predicted_word != "NEUTRAL":
#             prediction_queue.put({"status": "PREDICTED", "word": predicted_word})
#             time.sleep(2.0)

# # Start the prediction thread immediately if connection succeeded
# if ser and ser.is_open:
#     threading.Thread(target=run_prediction_thread, daemon=True).start()

# # --- 3. GENAI LOGIC AND PROMPT ---

# def get_current_time_string():
#     """Gets the current day and time as a user-friendly string."""
#     now = datetime.datetime.now()
#     return now.strftime("%A, %I:%M %p") 

# SYSTEM_PROMPT = """
# You are an expert AI assistant specializing in sign language interpretation. 
# Your task is to take a list of sign language keywords and convert them into 
# 3-5 natural, contextually appropriate English sentences. You will also be given 
# the current time to make smart decisions.

# --- RULES ---
# 1.  **EXPAND THE KEYWORD:** The user will provide a single keyword (like 'WATER'). You must generate sentences for all related concepts, as defined in the 'KEYWORD EXPANSION MAP'.
# 2.  **BE TIME-AWARE (CRITICAL):** If you receive the 'HELLO' keyword, you MUST select the *most appropriate* time-based greeting (Good Morning, Good Afternoon, Good Evening) and also include generic greetings.
# 3.  **GENERATE COMBINATIONS:** Create varied sentences using combinations of the concepts.
# 4.  **NATURAL LANGUAGE:** The sentences must be polite, natural, and conversational.
# 5.  **RETURN ONLY SENTENCES:** Return ONLY the sentences, each on a new line. Do not add any extra text or markdown.

# --- KEYWORD EXPANSION MAP ---
# * **'HELLO'**: Expands to "Hello", "Hi", "Hey there", AND the time-aware "Good Morning", "Good Afternoon", "Good Evening".
# * **'WATER'**: Expands to "water", "drink", "cold drink", "thirsty".
# * **'FOOD'**: Expands to "food", "eat", "hungry", "snack".
# * **'WASHROOM'**: Expands to "washroom", "restroom", "toilet", "bathroom".
# * **'NEED'**: Use as a direct verb "need".
# * **'NEUTRAL'**: This word should never be sent.
# """

# # --- 4. FASTAPI ENDPOINTS ---

# @app.get("/api/predict-queue")
# async def get_prediction_from_queue():
#     """Pulls the latest prediction from the queue for the UI."""
#     try:
#         data = prediction_queue.get_nowait()
#         return data
#     except queue.Empty:
#         return {"status": "WAITING"}

# # --- CRITICAL FIX FOR 422 ERROR AND UNDEFINED ---
# @app.post("/api/generate-sentence")
# async def generate_sentence_api(payload: dict):
#     """API endpoint to generate the final sentence (GenAI)."""
#     # Robustly extract the list of words
#     word_list = payload.get('word_list') 
    
#     if word_list is None or not isinstance(word_list, list):
#         return {"error": "Invalid input format. Expected a list of words."}, 400
    
#     if genai_model is None:
#         return {"error": "GenAI not configured."}, 500
    
#     current_time = get_current_time_string()
    
#     user_prompt = f"""
# Time: "{current_time}"
# Words: {str(word_list)}
# """
#     try:
#         response = genai_model.generate_content([SYSTEM_PROMPT, user_prompt])
#         # Return the sentence text inside the 'sentence' key as expected by the JS
#         return {"sentence": response.text} 
#     except Exception as e:
#         return {"error": f"GenAI API call failed: {e}"}, 500

# # --- 5. WEB INTERFACE (FRONTEND) ---

# html_content = """
# <!DOCTYPE html>
# <html>
# <head>
#     <title>Sign Language Translator</title>
#     <style>
#         body { font-family: 'Arial', sans-serif; background-color: #f4f7f9; color: #333; margin: 0; padding: 20px; }
#         .container { max-width: 600px; margin: auto; background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); }
#         h1 { text-align: center; color: #007bff; margin-bottom: 20px; }
#         .status { text-align: center; font-weight: bold; margin-bottom: 20px; padding: 10px; border-radius: 6px; }
#         .connected { background: #d4edda; color: #155724; }
#         .listening { background: #ffc10733; color: #856404; }
#         .error { background: #f8d7da; color: #721c24; }
        
#         .confirmation { background: #e2f0fb; padding: 20px; border-radius: 8px; text-align: center; margin-bottom: 20px; }
#         .detected-word { font-size: 32px; color: #28a745; font-weight: bold; margin-top: 10px; margin-bottom: 20px; }
        
#         .button-group { display: flex; justify-content: space-between; margin-bottom: 20px; }
#         .button-group button { flex-grow: 1; margin: 0 5px; padding: 12px; font-size: 16px; border: none; border-radius: 8px; cursor: pointer; transition: background-color 0.3s; color: white; }
        
#         .add-btn { background-color: #28a745; }
#         .add-btn:hover { background-color: #1e7e34; }
#         .ignore-btn { background-color: #dc3545; }
#         .ignore-btn:hover { background-color: #bd2130; }
#         .send-btn { background-color: #007bff; }
#         .send-btn:hover { background-color: #0056b3; }
#         .clear-btn { background-color: #6c757d; }
#         .clear-btn:hover { background-color: #5a6268; }

#         .buffer { font-size: 16px; color: #007bff; margin-top: 10px; padding: 10px; border: 1px dashed #007bff44; border-radius: 5px; min-height: 20px; }
#         .output-box { border: 1px solid #ddd; padding: 15px; border-radius: 8px; background: #f9f9f9; min-height: 100px; white-space: pre-wrap; margin-top: 15px; font-size: 14px; }
#     </style>
# </head>
# <body>
#     <div class="container">
#         <h1>Sign Language Web Translator</h1>
#         <div id="connection-status" class="status listening">Connecting to Glove (COM5)...</div>
        
#         <div id="confirmation-view" class="confirmation" style="display:none;">
#             <p>Gesture Detected:</p>
#             <div id="detected-word" class="detected-word"></div>
#             <div class="button-group">
#                 <button class="add-btn" onclick="confirmWord(true)">✅ Add to Sentence</button>
#                 <button class="ignore-btn" onclick="confirmWord(false)">❌ Ignore</button>
#             </div>
#         </div>
        
#         <div id="listen-view" style="display:block;">
#             <div class="status listening">Awaiting a Sign...</div>
#             <div class="data-stream-display">Performing the sign will automatically detect the word.</div>
#         </div>

#         <h2>Sentence Buffer</h2>
#         <div id="sentence-buffer" class="buffer">[]</div>
        
#         <div class="button-group">
#             <button class="send-btn" id="send-btn" onclick="sendToAI()">🤖 Send to AI</button>
#             <button class="clear-btn" onclick="clearBuffer()">🗑️ Clear</button>
#         </div>

#         <h2>AI Generated Sentence</h2>
#         <div id="ai-response" class="output-box"></div>
#     </div>

#     <script>
#         let sentenceBuffer = [];
#         let currentPrediction = null;
#         let predictionInterval;

#         // --- UI Update Functions ---
#         function updateStatus(text, type) {
#             const statusDiv = document.getElementById('connection-status');
#             statusDiv.innerText = text;
#             statusDiv.className = 'status ' + type;
#         }

#         function updateBuffer() {
#             document.getElementById('sentence-buffer').innerText = "[" + sentenceBuffer.join(', ') + "]";
#         }

#         function showConfirmation(word) {
#             currentPrediction = word;
#             document.getElementById('detected-word').innerText = word;
#             document.getElementById('listen-view').style.display = 'none';
#             document.getElementById('confirmation-view').style.display = 'block';
#             clearInterval(predictionInterval); 
#             updateStatus("Action Required", 'listening');
#         }

#         function resetToListen() {
#             currentPrediction = null;
#             document.getElementById('confirmation-view').style.display = 'none';
#             document.getElementById('listen-view').style.display = 'block';
#             updateStatus("✅ Connected & Listening...", 'connected');
#             startPredictionPolling(); 
#         }

#         // --- Core Action Functions ---
#         function confirmWord(add) {
#             if (add && currentPrediction) {
#                 sentenceBuffer.push(currentPrediction);
#                 updateBuffer();
#             }
#             document.getElementById('ai-response').innerText = "";
#             resetToListen();
#         }

#         function clearBuffer() {
#             sentenceBuffer = [];
#             updateBuffer();
#             document.getElementById('ai-response').innerText = "Buffer Cleared.";
#         }

#         // --- FINAL FIX: Asynchronous Fetch ---
#         async function sendToAI() {
#             if (sentenceBuffer.length === 0) {
#                 document.getElementById('ai-response').innerText = "Buffer is empty!";
#                 return;
#             }
            
#             document.getElementById('ai-response').innerText = "Generating sentence with AI... (This may take a moment)...";
#             document.getElementById('send-btn').disabled = true;

#             const currentBuffer = sentenceBuffer; 
#             clearBuffer(); 

#             try {
#                 // --- CRITICAL FIX: Send the list wrapped in a dictionary ---
#                 const response = await fetch('/api/generate-sentence', {
#                     method: 'POST',
#                     headers: { 'Content-Type': 'application/json' },
#                     // NOW sending {"word_list": ["WORD1", "WORD2"]}
#                     body: JSON.stringify({ word_list: currentBuffer }) 
#                 });
#                 // -----------------------------------------------------------

#                 const data = await response.json();
                
#                 document.getElementById('send-btn').disabled = false;

#                 if (response.ok) {
#                     // This is the fix for "undefined" - the JSON structure is now {sentence: "..."}
#                     document.getElementById('ai-response').innerText = data.sentence; 
#                 } else {
#                     document.getElementById('ai-response').innerText = `ERROR (${response.status}): ${data.error || 'Check server logs.'}`;
#                 }
#             } catch (error) {
#                 document.getElementById('send-btn').disabled = false;
#                 document.getElementById('ai-response').innerText = "Network Error: Could not reach backend or request timed out.";
#                 console.error('Fetch error:', error);
#             }
#         }
#         // --- END FINAL FIX ---
        
#         // --- Prediction Polling ---
#         function startPredictionPolling() {
#             if (predictionInterval) {
#                 clearInterval(predictionInterval);
#             }
#             predictionInterval = setInterval(checkPredictionQueue, 200); // Check every 200ms
#         }

#         function checkPredictionQueue() {
#             fetch('/api/predict-queue')
#                 .then(response => response.json())
#                 .then(data => {
#                     if (data.status === "PREDICTED") {
#                         showConfirmation(data.word);
#                     } else if (data.status === "ERROR") {
#                         updateStatus("❌ GLOVE DISCONNECTED", 'error');
#                         clearInterval(predictionInterval);
#                         alert("Glove has disconnected from COM5. Please restart the application.");
#                     }
#                 })
#                 .catch(error => {
#                     console.error('Polling error:', error);
#                     updateStatus("❌ BACKEND ERROR", 'error');
#                 });
#         }
        
#         // --- Start App ---
#         window.onload = () => {
#             // Check if backend connection succeeded (COM5 connected)
#             // Note: 'ser' is defined in the Python scope and checked in the HTML template.
#             if ("{{'FATAL' if ser is None else 'OK'}}" === 'FATAL') {
#                 updateStatus("FATAL: Cannot open COM5. Check cable/port.", 'error');
#             } else {
#                 updateStatus("✅ Connected & Listening...", 'connected');
#                 startPredictionPolling();
#             }
#         };

#     </script>
# </body>
# </html>
# """

# @app.get("/", response_class=HTMLResponse)
# async def get_html():
#     global ser
#     return HTMLResponse(content=html_content, status_code=200)

import serial
import time
import numpy as np
import joblib
import google.generativeai as genai
import datetime 
import os                 
from dotenv import load_dotenv
import threading
import queue
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import json

# --- 0. INITIALIZATION & CONFIGURATION ---

# Load environment variables for security
load_dotenv()
# Note: GOOGLE_API_KEY is expected to be loaded from your .env file
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if GOOGLE_API_KEY is None:
    print("Error: GOOGLE_API_KEY not found in .env file.")
    GOOGLE_API_KEY = "DUMMY_KEY" # Use dummy if missing to allow graceful startup check

# --- Model Loading (Global) ---
try:
    # Ensure these paths are correct relative to where uvicorn is run
    model = joblib.load("sign_model.joblib")
    scaler = joblib.load("scaler.joblib")
    le = joblib.load("label_encoder.joblib")
    print("ML Models loaded.")
except FileNotFoundError:
    print("FATAL: ML Models not found. Run train_model.py first.")
    exit()

# --- Serial Port Setup (Global Connection) ---
COM_PORT = 'COM5'
BAUD_RATE = 115200
WINDOW_SECONDS = 1.5
ser = None
try:
    ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
    print(f"SUCCESS: Connected to Serial Port {COM_PORT}. Starting prediction thread.")
    ser.flushInput()
except serial.SerialException as e:
    print(f"FATAL: Could not open port {COM_PORT}. Check device connection.")
    ser = None

# --- GenAI Setup (Global) ---
genai_model = None
# Switched to gemini-2.5-flash for better web app performance
if GOOGLE_API_KEY != "DUMMY_KEY":
    try:
        genai.configure(api_key=GOOGLE_API_KEY)
        genai_model = genai.GenerativeModel('models/gemini-2.5-flash') 
        print("GenAI model configured.")
    except Exception as e:
        print(f"GenAI model failed to configure: {e}")
        genai_model = None
else:
    print("Warning: GenAI not configured due to missing API key.")

# --- GLOBAL QUEUES for Real-Time Prediction ---
prediction_queue = queue.Queue()

app = FastAPI() # Ensure FastAPI app is initialized early

# --- 1. EXPERT FEATURE CALCULATION ---
def calculate_features_live(data_window):
    # This is your full 52-feature logic
    if not data_window: return None
    np_data = np.array(data_window)
    if np_data.shape[1] != 9: return None
    means = np.mean(np_data, axis=0)
    stds = np.std(np_data, axis=0)
    
    original_features = []
    for i in range(9):
        original_features.extend([means[i], stds[i], np.max(np_data, axis=0)[i], np.min(np_data, axis=0)[i]])
    
    f_means = means[0:6]
    diffs = [f_means[0] - f_means[1], f_means[1] - f_means[2], f_means[2] - f_means[3], f_means[3] - f_means[4], f_means[4] - f_means[5]]
    ratios = [f_means[0] / (f_means[1] + 1e-6), f_means[1] / (f_means[2] + 1e-6), f_means[2] / (f_means[3] + 1e-6), f_means[3] / (f_means[4] + 1e-6), f_means[4] / (f_means[5] + 1e-6)]
    f_all_mean = np.mean(f_means)
    f_all_std = np.std(f_means)
    f_palm_means = f_means[1:4]
    f_palm_mean = np.mean(f_palm_means)
    f_thumb_palm_ratio = f_means[0] / (f_palm_mean + 1e-6)
    f_pinky_palm_ratio = f_means[4] / (f_palm_mean + 1e-6)
    overall_features = [f_all_mean, f_all_std, f_palm_mean, np.std(f_palm_means), f_thumb_palm_ratio, f_pinky_palm_ratio]
    all_features = original_features + diffs + ratios + overall_features
    
    return all_features, stds

# --- 2. THE BACKGROUND PREDICTION THREAD ---
def run_prediction_thread():
    if not ser or not ser.is_open:
        prediction_queue.put({"status": "ERROR", "word": "Glove Disconnected"})
        return
    
    print("Waiting for stable sensor data stream...")
    # Initial read to find the start of a clean stream
    try:
        ser.read_all()
        time.sleep(5) 
        while True:
            # FIX 1: Add robust error handling for serial decode
            try:
                line = ser.readline().decode('utf-8').strip()
            except UnicodeDecodeError:
                # Skip the bad line and continue the loop
                print("Warning: Skipped bad serial line (UnicodeDecodeError).")
                continue 

            if ',' in line:
                print("Data stream started. Beginning prediction.")
                break
    except serial.SerialException:
        prediction_queue.put({"status": "ERROR", "word": "Glove Disconnected"})
        return

    while True:
        data_window = []
        start_time = time.time()
        
        try:
            while time.time() - start_time < WINDOW_SECONDS:
                # FIX 1: Add robust error handling inside the window collection loop too
                try:
                    line = ser.readline().decode('utf-8').strip()
                except UnicodeDecodeError:
                    print("Warning: Skipped bad serial line (UnicodeDecodeError).")
                    continue
                
                if ',' in line:
                    try:
                        values = [float(v) for v in line.split(',')]
                        if len(values) == 9:
                            data_window.append(values)
                    except ValueError:
                        pass
        except serial.SerialException:
            prediction_queue.put({"status": "ERROR", "word": "Glove Disconnected"})
            return 

        if not data_window or len(data_window) < 10:
            continue

        result = calculate_features_live(data_window)
        if result is None:
            continue

        features, stds = result
        
        # Software Override Patch: Force NEUTRAL if movement is too low
        total_movement = stds[6] + stds[7] + stds[8]
        MOVEMENT_THRESHOLD = 3.0 
        
        if total_movement < MOVEMENT_THRESHOLD:
            predicted_word = "NEUTRAL"
        else:
            # Suppress sklearn UserWarning about feature names (as seen in user logs)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                features_scaled = scaler.transform([features])
            prediction_numeric = model.predict(features_scaled)[0]
            predicted_word = le.inverse_transform([prediction_numeric])[0]

        if predicted_word != "NEUTRAL":
            prediction_queue.put({"status": "PREDICTED", "word": predicted_word})
            time.sleep(2.0)

# Start the prediction thread immediately if connection succeeded
if ser and ser.is_open:
    threading.Thread(target=run_prediction_thread, daemon=True).start()

# --- 3. GENAI LOGIC AND PROMPT ---

def get_current_time_string():
    """Gets the current day and time as a user-friendly string."""
    now = datetime.datetime.now()
    return now.strftime("%A, %I:%M %p") 

SYSTEM_PROMPT = """
You are an expert AI assistant specializing in sign language interpretation. 
Your task is to take a list of sign language keywords and convert them into 
10-12 natural, contextually appropriate English sentences. You will also be given 
the current time to make smart decisions.

--- RULES ---
1.  **EXPAND THE KEYWORD:** The user will provide a single keyword (like 'WATER'). You must generate sentences for all related concepts, as defined in the 'KEYWORD EXPANSION MAP'.
2.  **BE TIME-AWARE (CRITICAL):** If you receive the 'HELLO' keyword, you MUST select the *most appropriate* time-based greeting (Good Morning, Good Afternoon, Good Evening) and also include generic greetings.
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
"""

# --- 4. FASTAPI ENDPOINTS ---

@app.get("/api/predict-queue")
async def get_prediction_from_queue():
    """Pulls the latest prediction from the queue for the UI."""
    try:
        data = prediction_queue.get_nowait()
        return data
    except queue.Empty:
        return {"status": "WAITING"}

@app.post("/api/generate-sentence")
async def generate_sentence_api(payload: dict):
    """API endpoint to generate the final sentence (GenAI)."""
    word_list = payload.get('word_list') 
    
    if word_list is None or not isinstance(word_list, list):
        return {"error": "Invalid input format. Expected a list of words."}, 400
    
    if genai_model is None:
        return {"error": "GenAI not configured. Check GOOGLE_API_KEY."}, 500
    
    current_time = get_current_time_string()
    
    user_prompt = f"""
Time: "{current_time}"
Words: {str(word_list)}
"""
    try:
        # Using gemini-2.5-flash for speed
        response = genai_model.generate_content([SYSTEM_PROMPT, user_prompt])
        return {"sentence": response.text} 
    except Exception as e:
        return {"error": f"GenAI API call failed: {e}"}, 500

# --- 5. WEB INTERFACE (FRONTEND) ---

# HTML updated with TTS functionality and status injection
# html_content = """
# <!DOCTYPE html>
# <html>
# <head>
#     <title>Sign Language Translator</title>
#     <style>
#         body { font-family: 'Arial', sans-serif; background-color: #f4f7f9; color: #333; margin: 0; padding: 20px; }
#         .container { max-width: 600px; margin: auto; background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); }
#         h1 { text-align: center; color: #007bff; margin-bottom: 20px; }
#         .status { text-align: center; font-weight: bold; margin-bottom: 20px; padding: 10px; border-radius: 6px; }
#         .connected { background: #d4edda; color: #155724; }
#         .listening { background: #ffc10733; color: #856404; }
#         .error { background: #f8d7da; color: #721c24; }
        
#         .confirmation { background: #e2f0fb; padding: 20px; border-radius: 8px; text-align: center; margin-bottom: 20px; }
#         .detected-word { font-size: 32px; color: #28a745; font-weight: bold; margin-top: 10px; margin-bottom: 20px; }
        
#         .button-group { display: flex; justify-content: space-between; margin-bottom: 20px; }
#         .button-group button { flex-grow: 1; margin: 0 5px; padding: 12px; font-size: 16px; border: none; border-radius: 8px; cursor: pointer; transition: background-color 0.3s; color: white; }
        
#         .add-btn { background-color: #28a745; }
#         .add-btn:hover { background-color: #1e7e34; }
#         .ignore-btn { background-color: #dc3545; }
#         .ignore-btn:hover { background-color: #bd2130; }
#         .send-btn { background-color: #007bff; }
#         .send-btn:hover { background-color: #0056b3; }
#         .clear-btn { background-color: #6c757d; }
#         .clear-btn:hover { background-color: #5a6268; }

#         .buffer { font-size: 16px; color: #007bff; margin-top: 10px; padding: 10px; border: 1px dashed #007bff44; border-radius: 5px; min-height: 20px; }
        
#         /* Styles for Sentence Buttons */
#         #ai-response {
#             display: flex;
#             flex-direction: column;
#             gap: 10px;
#             min-height: 100px;
#             padding: 15px;
#             border: 1px solid #ddd;
#             border-radius: 8px;
#             background: #f9f9f9;
#         }
#         .sentence-btn {
#             background-color: #fff;
#             color: #007bff;
#             border: 2px solid #007bff;
#             padding: 10px;
#             border-radius: 6px;
#             text-align: left;
#             cursor: pointer;
#             transition: background-color 0.1s, transform 0.1s;
#             line-height: 1.4;
#         }
#         .sentence-btn:hover {
#             background-color: #e2f0fb;
#             transform: scale(1.01);
#         }
#     </style>
# </head>
# <body data-serial-status="SERIAL_STATUS_PLACEHOLDER"> <!-- Used for reliable status injection -->
#     <div class="container">
#         <h1>Sign Language Web Translator</h1>
#         <div id="connection-status" class="status listening">Connecting to Glove (COM5)...</div>
        
#         <div id="confirmation-view" class="confirmation" style="display:none;">
#             <p>Gesture Detected:</p>
#             <div id="detected-word" class="detected-word"></div>
#             <div class="button-group">
#                 <button class="add-btn" onclick="confirmWord(true)">✅ Add to Sentence</button>
#                 <button class="ignore-btn" onclick="confirmWord(false)">❌ Ignore</button>
#             </div>
#         </div>
        
#         <div id="listen-view" style="display:block;">
#             <div class="status listening">Awaiting a Sign...</div>
#             <div class="data-stream-display">Performing the sign will automatically detect the word.</div>
#         </div>

#         <h2>Sentence Buffer</h2>
#         <div id="sentence-buffer" class="buffer">[]</div>
        
#         <div class="button-group">
#             <button class="send-btn" id="send-btn" onclick="sendToAI()">🤖 Send to AI</button>
#             <button class="clear-btn" onclick="clearBuffer()">🗑️ Clear</button>
#         </div>

#         <h2>AI Generated Sentence (Click to Speak!)</h2>
#         <div id="ai-response">Awaiting translation...</div>
#     </div>

#     <script>
#         let sentenceBuffer = [];
#         let currentPrediction = null;
#         let predictionInterval;
#         // Check for SpeechSynthesis support
#         const synth = window.speechSynthesis; 

#         // --- Core Action Functions ---
#         function speak(text) {
#             if (!synth) {
#                 console.error("Text-to-Speech not supported in this browser/environment.");
#                 return;
#             }
#             if (synth.speaking) {
#                 synth.cancel(); // Stop current speech if any
#             }
#             const utterance = new SpeechSynthesisUtterance(text);
#             utterance.rate = 1.0; // Normal speech rate
#             synth.speak(utterance);
#         }

#         function updateStatus(text, type) {
#             const statusDiv = document.getElementById('connection-status');
#             statusDiv.innerText = text;
#             statusDiv.className = 'status ' + type;
#         }

#         function updateBuffer() {
#             document.getElementById('sentence-buffer').innerText = "[" + sentenceBuffer.join(', ') + "]";
#         }

#         function showConfirmation(word) {
#             currentPrediction = word;
#             document.getElementById('detected-word').innerText = word;
#             document.getElementById('listen-view').style.display = 'none';
#             document.getElementById('confirmation-view').style.display = 'block';
#             clearInterval(predictionInterval); 
#             updateStatus("Action Required: Confirm Word", 'listening');
#         }

#         function resetToListen() {
#             currentPrediction = null;
#             document.getElementById('confirmation-view').style.display = 'none';
#             document.getElementById('listen-view').style.display = 'block';
#             updateStatus("✅ Connected & Listening...", 'connected');
#             startPredictionPolling(); 
#         }

#         function confirmWord(add) {
#             if (add && currentPrediction) {
#                 sentenceBuffer.push(currentPrediction);
#                 updateBuffer();
#             }
#             document.getElementById('ai-response').innerHTML = "Awaiting translation..."; // Reset response
#             resetToListen();
#         }

#         function clearBuffer() {
#             sentenceBuffer = [];
#             updateBuffer();
#             document.getElementById('ai-response').innerHTML = "Buffer Cleared.";
#         }

#         // Renders sentences as SPEAKABLE buttons
#         function renderSentences(responseText) {
#             const responseDiv = document.getElementById('ai-response');
#             responseDiv.innerHTML = ""; // Clear the loading message

#             if (!responseText) {
#                  responseDiv.innerText = "No sentences generated.";
#                  return;
#             }

#             // Split the response text by newline, filter out empty lines, and create buttons
#             const sentences = responseText.split('\n').filter(s => s.trim() !== '');

#             if (sentences.length === 0) {
#                 responseDiv.innerText = "No valid sentences were returned by the AI.";
#                 return;
#             }

#             sentences.forEach(sentence => {
#                 const btn = document.createElement('button');
#                 btn.className = 'sentence-btn';
#                 btn.innerText = sentence.trim();
#                 btn.onclick = () => speak(sentence.trim()); // Call speak function on click
#                 responseDiv.appendChild(btn);
#             });
#         }
        
#         // --- Asynchronous Fetch Logic ---
#         async function sendToAI() {
#             if (sentenceBuffer.length === 0) {
#                 document.getElementById('ai-response').innerText = "Buffer is empty!";
#                 return;
#             }
            
#             document.getElementById('ai-response').innerHTML = "Generating sentence with AI... (This may take a moment)...";
#             document.getElementById('send-btn').disabled = true;

#             const currentBuffer = sentenceBuffer; 
#             clearBuffer(); 

#             try {
#                 // Fetch call to the backend
#                 const response = await fetch('/api/generate-sentence', {
#                     method: 'POST',
#                     headers: { 'Content-Type': 'application/json' },
#                     body: JSON.stringify({ word_list: currentBuffer }) 
#                 });

#                 const data = await response.json();
                
#                 document.getElementById('send-btn').disabled = false;

#                 if (response.ok) {
#                     // Send the raw sentence text to the new renderer
#                     renderSentences(data.sentence); 
#                 } else {
#                     document.getElementById('ai-response').innerText = `ERROR (${response.status}): ${data.error || 'Check server logs.'}`;
#                 }
#             } catch (error) {
#                 document.getElementById('send-btn').disabled = false;
#                 document.getElementById('ai-response').innerText = "Network Error: Could not reach backend or request timed out.";
#                 console.error('Fetch error during sendToAI:', error);
#             }
#         }
        
#         // --- Prediction Polling ---
#         function startPredictionPolling() {
#             if (predictionInterval) {
#                 clearInterval(predictionInterval);
#             }
#             predictionInterval = setInterval(checkPredictionQueue, 200); // Check every 200ms
#         }

#         function checkPredictionQueue() {
#             fetch('/api/predict-queue')
#                 .then(response => {
#                     if (!response.ok) {
#                          throw new Error('HTTP error ' + response.status);
#                     }
#                     return response.json();
#                 })
#                 .then(data => {
#                     if (data.status === "PREDICTED") {
#                         showConfirmation(data.word);
#                     } else if (data.status === "ERROR") {
#                         // CRITICAL: Glove has disconnected
#                         console.error("CRITICAL: Glove has disconnected from COM5. Polling stopped.");
#                         updateStatus("❌ GLOVE DISCONNECTED (Reload to Retry)", 'error');
#                         clearInterval(predictionInterval);
#                     }
#                 })
#                 .catch(error => {
#                     // Catch network/fetch errors or HTTP errors
#                     console.error('Polling network or HTTP error. Check backend process.', error);
#                     // This error means the backend server might have crashed or stopped responding.
#                     updateStatus("❌ BACKEND POLLING FAILED (Check console and server logs)", 'error');
#                     clearInterval(predictionInterval);
#                 });
#         }
        
#         // --- Start App ---
#         window.onload = () => {
#             // FIX: Read status from the data attribute on the body, which is reliably injected by Python.
#             const serialStatus = document.body.getAttribute('data-serial-status');

#             if (serialStatus === 'FATAL') {
#                 updateStatus("FATAL: Cannot open COM5. Check cable/port and restart.", 'error');
#             } else {
#                 // Initial success status is set here, then polling starts
#                 updateStatus("✅ Connected & Listening...", 'connected');
#                 startPredictionPolling();
#             }
#         };

#     </script>
# </body>
# </html>
# """

html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>Sign Language Translator</title>
    <style>
        body { font-family: 'Arial', sans-serif; background-color: #f4f7f9; color: #333; margin: 0; padding: 20px; }
        .container { max-width: 600px; margin: auto; background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); }
        h1 { text-align: center; color: #007bff; margin-bottom: 20px; }
        .status { text-align: center; font-weight: bold; margin-bottom: 20px; padding: 10px; border-radius: 6px; }
        .connected { background: #d4edda; color: #155724; }
        .listening { background: #ffc10733; color: #856404; }
        .error { background: #f8d7da; color: #721c24; }
        
        .confirmation { background: #e2f0fb; padding: 20px; border-radius: 8px; text-align: center; margin-bottom: 20px; }
        .detected-word { font-size: 32px; color: #28a745; font-weight: bold; margin-top: 10px; margin-bottom: 20px; }
        
        .button-group { display: flex; justify-content: space-between; margin-bottom: 20px; }
        .button-group button { flex-grow: 1; margin: 0 5px; padding: 12px; font-size: 16px; border: none; border-radius: 8px; cursor: pointer; transition: background-color 0.3s; color: white; }
        
        .add-btn { background-color: #28a745; }
        .add-btn:hover { background-color: #1e7e34; }
        .ignore-btn { background-color: #dc3545; }
        .ignore-btn:hover { background-color: #bd2130; }
        .send-btn { background-color: #007bff; }
        .send-btn:hover { background-color: #0056b3; }
        .clear-btn { background-color: #6c757d; }
        .clear-btn:hover { background-color: #5a6268; }

        .buffer { font-size: 16px; color: #007bff; margin-top: 10px; padding: 10px; border: 1px dashed #007bff44; border-radius: 5px; min-height: 20px; }
        .output-box { border: 1px solid #ddd; padding: 15px; border-radius: 8px; background: #f9f9f9; min-height: 100px; white-space: pre-wrap; margin-top: 15px; font-size: 14px; }

        /* --- NEW STYLE FOR AI SENTENCE BUTTONS --- */
        .sentence-button {
            display: block;
            width: 100%;
            padding: 12px;
            margin-bottom: 8px;
            font-size: 16px;
            border: 1px solid #007bff;
            border-radius: 8px;
            cursor: pointer;
            background-color: #f0f7ff;
            color: #0056b3;
            text-align: left;
            transition: background-color 0.3s;
            box-sizing: border-box; /* Ensures padding doesn't break width */
        }
        .sentence-button:hover {
            background-color: #dcebff;
        }
        /* --- END NEW STYLE --- */

    </style>
</head>
<body>
    <div class="container">
        <h1>Sign Language Web Translator</h1>
        <div id="connection-status" class="status listening">Connecting to Glove (COM5)...</div>
        
        <div id="confirmation-view" class="confirmation" style="display:none;">
            <p>Gesture Detected:</p>
            <div id="detected-word" class="detected-word"></div>
            <div class="button-group">
                <button class="add-btn" onclick="confirmWord(true)">✅ Add to Sentence</button>
                <button class="ignore-btn" onclick="confirmWord(false)">❌ Ignore</button>
            </div>
        </div>
        
        <div id="listen-view" style="display:block;">
            <div class="status listening">Awaiting a Sign...</div>
            <div class="data-stream-display">Performing the sign will automatically detect the word.</div>
        </div>

        <h2>Sentence Buffer</h2>
        <div id="sentence-buffer" class="buffer">[]</div>
        
        <div class="button-group">
            <button class="send-btn" id="send-btn" onclick="sendToAI()">🤖 Send to AI</button>
            <button class="clear-btn" onclick="clearBuffer()">🗑️ Clear</button>
        </div>

        <h2>AI Generated Sentence</h2>
        <div id="ai-response" class="output-box"></div>
    </div>

    <script>
        let sentenceBuffer = [];
        let currentPrediction = null;
        let predictionInterval;

        // --- NEW SPEECH SYNTHESIS FUNCTION ---
        function speakSentence(text) {
            if ('speechSynthesis' in window) {
                // Cancel any ongoing speech to prevent overlap
                window.speechSynthesis.cancel();
                
                const utterance = new SpeechSynthesisUtterance(text);
                utterance.lang = 'en-US'; // Set language
                window.speechSynthesis.speak(utterance);
            } else {
                alert("Sorry, your browser does not support text-to-speech.");
            }
        }
        // --- END NEW FUNCTION ---

        // --- UI Update Functions ---
        function updateStatus(text, type) {
            const statusDiv = document.getElementById('connection-status');
            statusDiv.innerText = text;
            statusDiv.className = 'status ' + type;
        }

        function updateBuffer() {
            document.getElementById('sentence-buffer').innerText = "[" + sentenceBuffer.join(', ') + "]";
        }

        function showConfirmation(word) {
            currentPrediction = word;
            document.getElementById('detected-word').innerText = word;
            document.getElementById('listen-view').style.display = 'none';
            document.getElementById('confirmation-view').style.display = 'block';
            clearInterval(predictionInterval); 
            updateStatus("Action Required", 'listening');
        }

        function resetToListen() {
            currentPrediction = null;
            document.getElementById('confirmation-view').style.display = 'none';
            document.getElementById('listen-view').style.display = 'block';
            updateStatus("✅ Connected & Listening...", 'connected');
            startPredictionPolling(); 
        }

        // --- Core Action Functions ---
        function confirmWord(add) {
            if (add && currentPrediction) {
                sentenceBuffer.push(currentPrediction);
                updateBuffer();
            }
            // Clear the AI response buttons when a new word is actioned
            document.getElementById('ai-response').innerHTML = "";
            resetToListen();
        }

        function clearBuffer() {
            sentenceBuffer = [];
            updateBuffer();
            document.getElementById('ai-response').innerText = "Buffer Cleared.";
        }

        // --- MODIFIED Asynchronous Fetch ---
        async function sendToAI() {
            if (sentenceBuffer.length === 0) {
                document.getElementById('ai-response').innerText = "Buffer is empty!";
                return;
            }
            
            const aiResponseDiv = document.getElementById('ai-response');
            aiResponseDiv.innerText = "Generating sentence with AI... (This may take a moment)...";
            document.getElementById('send-btn').disabled = true;

            const currentBuffer = sentenceBuffer; 
            clearBuffer(); 

            try {
                const response = await fetch('/api/generate-sentence', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ word_list: currentBuffer }) 
                });

                const data = await response.json();
                
                document.getElementById('send-btn').disabled = false;

                // --- MODIFICATION START ---
                if (response.ok) {
                    aiResponseDiv.innerHTML = ''; // Clear the "Generating..." text

                    // Split the response text by newlines
                    const sentences = data.sentence.split('\\n');
                    
                    sentences.forEach(sentence => {
                        const trimmedSentence = sentence.trim();
                        if (trimmedSentence) { // Only create buttons for non-empty lines
                            const button = document.createElement('button');
                            button.innerText = trimmedSentence;
                            button.className = 'sentence-button'; // Apply new CSS class
                            
                            // Add the click event listener to speak the sentence
                            button.addEventListener('click', () => speakSentence(trimmedSentence));
                            
                            aiResponseDiv.appendChild(button);
                        }
                    });
                // --- MODIFICATION END ---

                } else {
                    aiResponseDiv.innerText = `ERROR (${response.status}): ${data.error || 'Check server logs.'}`;
                }
            } catch (error) {
                document.getElementById('send-btn').disabled = false;
                document.getElementById('ai-response').innerText = "Network Error: Could not reach backend or request timed out.";
                console.error('Fetch error:', error);
            }
        }
        // --- END MODIFIED FUNCTION ---
        
        // --- Prediction Polling ---
        function startPredictionPolling() {
            if (predictionInterval) {
                clearInterval(predictionInterval);
            }
            predictionInterval = setInterval(checkPredictionQueue, 200); // Check every 200ms
        }

        function checkPredictionQueue() {
            fetch('/api/predict-queue')
                .then(response => response.json())
                .then(data => {
                    if (data.status === "PREDICTED") {
                        showConfirmation(data.word);
                    } else if (data.status === "ERROR") {
                        updateStatus("❌ GLOVE DISCONNECTED", 'error');
                        clearInterval(predictionInterval);
                        alert("Glove has disconnected from COM5. Please restart the application.");
                    }
                })
                .catch(error => {
                    console.error('Polling error:', error);
                    updateStatus("❌ BACKEND ERROR", 'error');
                });
        }
        
        // --- Start App ---
        window.onload = () => {
            // Check if backend connection succeeded (COM5 connected)
            // Note: 'ser' is defined in the Python scope and checked in the HTML template.
            if ("{{'FATAL' if ser is None else 'OK'}}" === 'FATAL') {
                updateStatus("FATAL: Cannot open COM5. Check cable/port.", 'error');
            } else {
                updateStatus("✅ Connected & Listening...", 'connected');
                startPredictionPolling();
            }
        };

    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def get_html():
    global ser
    # Determine the status string
    status = 'FATAL' if ser is None else 'OK'
    
    # Inject the determined status into the HTML body's data attribute
    html_with_status = html_content.replace(
        "SERIAL_STATUS_PLACEHOLDER", 
        status
    )
    return HTMLResponse(content=html_with_status, status_code=200)