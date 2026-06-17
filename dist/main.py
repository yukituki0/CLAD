import os
import cv2
import numpy as np
from PIL import ImageGrab
import ctypes
import time
import socket
import sys
import threading
import tkinter as tk
import requests   
import shutil    

# Suppress TensorFlow / Keras warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.models import load_model

# Fix Windows DPI scaling issue
ctypes.windll.user32.SetProcessDPIAware()

# [Configuration] AI, Network, and Cloud Storage Settings
TARGET_IP = "127.0.0.1"
TARGET_PORT = 5005
IMG_SIZE = 64

# ★ MATCHED WITH TRAIN.PY: Adjusted from 30 to 10 to prevent dimension crash!
SEQUENCE_LENGTH = 10 
NUM_LUTS = 3

# ★ Dynamic Path Resolution: Automatically targets the exact directory of main.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ★ [Google Drive Direct Link] Put your converted Docs/UC URL here!
ONLINE_MODEL_URL = "https://docs.google.com/"
LOCAL_MODEL_PATH = os.path.join(BASE_DIR, "color_mood_model.keras")

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
frame_sequence = []
is_running = True       
current_model = None    
model_lock = threading.Lock()  # Thread lock to prevent crash during hot-swap

# [Fallback Architecture] Generic model structure used as a backup
def build_fallback_model():
    inputs = layers.Input(shape=(SEQUENCE_LENGTH, IMG_SIZE, IMG_SIZE, 3))
    x = layers.TimeDistributed(layers.Conv2D(16, (3, 3), activation='relu'))(inputs)
    x = layers.TimeDistributed(layers.MaxPooling2D((2, 2)))(x)
    x = layers.TimeDistributed(layers.Conv2D(32, (3, 3), activation='relu'))(x)
    x = layers.TimeDistributed(layers.GlobalAveragePooling2D())(x)
    x = layers.LSTM(64, activation='tanh', return_sequences=False)(x)
    outputs = layers.Dense(NUM_LUTS, activation='softmax')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='categorical_crossentropy')
    return model

# [Model Management] Safely load local network weights
def load_local_brain():
    global current_model
    model_lock.acquire()
    try:
        if os.path.exists(LOCAL_MODEL_PATH):
            print(f"[Brain] Loading neural network weights from: {LOCAL_MODEL_PATH}")
            current_model = load_model(LOCAL_MODEL_PATH)
            lbl_status.config(text="Status: Active (Trained Cloud Brain)", fg="#4ea8de")
        else:
            print(f"[Brain] Local weight file missing at {LOCAL_MODEL_PATH}. Initializing fallback model.")
            current_model = build_fallback_model()
            lbl_status.config(text="Status: Active (Untrained Fallback)", fg="#e63946")
    except Exception as e:
        print(f"[Brain Error] Local load routine failed: {e}")
        current_model = build_fallback_model()
        lbl_status.config(text="Status: Error (Running Fallback)", fg="#e63946")
    finally:
        model_lock.release()

# [Core Engine Thread] Background screen processing pipeline
def ai_engine_loop(lbl_fps, lbl_data):
    global is_running, frame_sequence, current_model
    
    print("[AI Engine] Background capture and prediction stream active.")
    
    while is_running:
        start_time = time.time()
        try:
            # 1. Pipeline Input: Capture and normalize workspace pixels
            screen = ImageGrab.grab()
            frame = np.array(screen)
            resized_frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            normalized_frame = resized_frame / 255.0
            
            frame_sequence.append(normalized_frame)
            if len(frame_sequence) > SEQUENCE_LENGTH:
                frame_sequence.pop(0)
                
            # 2. Pipeline Core: Sequence inference and real-time UDP dispatch
            if len(frame_sequence) == SEQUENCE_LENGTH:
                input_data = np.expand_dims(np.array(frame_sequence), axis=0)
                
                with model_lock:
                    prediction = current_model(input_data, training=False)[0].numpy()
                
                warm_lut = round(prediction[0] * 100, 1)
                cool_lut = round(prediction[1] * 100, 1)
                dark_lut = round(prediction[2] * 100, 1)
                
                message = f"{warm_lut},{cool_lut},{dark_lut}"
                sock.sendto(message.encode(), (TARGET_IP, TARGET_PORT))
                
                fps = round(1.0 / (time.time() - start_time), 1)
                
                # Dynamically update management UI strings
                lbl_fps.config(text=f"Processing Speed: {fps:.1f} FPS")
                lbl_data.config(text=f"Live Output: W-{warm_lut:.1f}% / C-{cool_lut:.1f}% / D-{dark_lut:.1f}%")
                
        except Exception as e:
            print(f"[AI Loop Error] Exception detected during calculation loop: {e}")
            pass
            
        time.sleep(0.01)

# [Cloud Sync Thread] Dynamic hot-swapping routine via remote server
def download_and_sync_model():
    print(f"[Cloud Sync] Accessing remote model cluster: {ONLINE_MODEL_URL}")
    lbl_status.config(text="Status: Downloading Weights...", fg="#f77f00")
    btn_sync.config(state="disabled", text="Synchronizing...")

    temp_model_path = os.path.join(BASE_DIR, "temp_color_mood_model.keras")
    try:
        # Step 1: Secure bypass mechanism for Google Drive large file warnings
        session = requests.Session()
        response = session.get(ONLINE_MODEL_URL, stream=True)
        
        confirm_token = None
        for key, value in response.cookies.items():
            if key.startswith('download_warning'):
                confirm_token = value
                break
                
        if confirm_token:
            redirect_url = ONLINE_MODEL_URL + f"&confirm={confirm_token}"
            response = session.get(redirect_url, stream=True)

        # Step 2: Download segments to temp track
        response.raise_for_status()
        with open(temp_model_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        
        print("[Cloud Sync] Download completed. Intercepting core to hot-swap weight tracks.")
        
        # Step 3: Swap file pointers and safely re-trigger memory load
        if os.path.exists(temp_model_path) and os.path.getsize(temp_model_path) > 1000:
            shutil.move(temp_model_path, LOCAL_MODEL_PATH)
            load_local_brain()
            print("[Cloud Sync] Network sync operation completed successfully.")
            lbl_status.config(text="Status: Sync Complete (Cloud Brain Loaded)", fg="#52b788")
        else:
            raise ValueError("Downloaded file is invalid or empty. Check drive link permissions.")
        
    except Exception as e:
        print(f"[Cloud Sync Error] Deployment script aborted: {e}")
        lbl_status.config(text="Status: Sync Failed (Network Timeout)", fg="#e63946")
        if os.path.exists(temp_model_path):
            os.remove(temp_model_path)
        
    finally:
        btn_sync.config(state="normal", text="SYNC MODEL FROM CLOUD")

def start_sync_thread():
    sync_thread = threading.Thread(target=download_and_sync_model, daemon=True)
    sync_thread.start()

# [Process Control] Safe termination stack
def on_closing():
    global is_running
    print("[System] Commencing shutdown protocol for AI Engine and Dashboard.")
    is_running = False  
    sock.close()        
    root.destroy()      
    sys.exit(0)

# [Dashboard Panel Layout] Dark-mode minimal telemetry interface
print("[System] Rendering visual telemetry dashboard UI.")
root = tk.Tk()
root.title("AI Engine Telemetry Dashboard")
root.geometry("500x400")
root.resizable(False, False)
root.protocol("WM_DELETE_WINDOW", on_closing) 

BG_COLOR = "#1e1e24"
TITLE_COLOR = "#4ea8de"
FG_COLOR = "#ffffff"
root.configure(bg=BG_COLOR)

lbl_title = tk.Label(root, text="DISPLAY CONTROL PROGRAM", font=("Arial", 11, "bold"), fg=TITLE_COLOR, bg=BG_COLOR)
lbl_title.pack(pady=12)

lbl_status = tk.Label(root, text="Status: Initializing Controller...", font=("Arial", 9, "italic"), fg=FG_COLOR, bg=BG_COLOR)
lbl_status.pack(pady=5)

btn_sync = tk.Button(root, text="SYNC MODEL FROM CLOUD", command=start_sync_thread, 
                      font=("Arial", 9, "bold"), fg="#ffffff", bg="#f77f00", 
                      activebackground="#fcbf49", activeforeground="#ffffff",
                      relief="flat", width=32)
btn_sync.pack(pady=10)

lbl_fps = tk.Label(root, text="Processing Speed: Awaking Neural Network...", font=("Arial", 10), fg=FG_COLOR, bg=BG_COLOR)
lbl_fps.pack(pady=5)

lbl_data = tk.Label(root, text="Live Output: Waiting for signal inputs...", font=("Arial", 10), fg="#a8dadc", bg=BG_COLOR)
lbl_data.pack(pady=5)

btn_close = tk.Button(root, text="STOP CORE & EXIT", command=on_closing, 
                      font=("Arial", 10, "bold"), fg="#ffffff", bg="#e63946", 
                      activebackground="#d62828", activeforeground="#ffffff",
                      relief="flat", width=32, height=1)
btn_close.pack(pady=15)

#Initialization Entry
load_local_brain()

ai_thread = threading.Thread(target=ai_engine_loop, args=(lbl_fps, lbl_data), daemon=True)
ai_thread.start()

root.mainloop()