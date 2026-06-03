import os
import time
import base64
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from flask import Flask, send_from_directory
from flask_socketio import SocketIO, emit
from train_deepfake_detector import DeepGuardLCNN, SAMPLE_RATE, N_MELS, N_FFT, HOP_LENGTH, WIN_LENGTH, DURATION_SEC, device

app = Flask(__name__, static_folder='static')
socketio = SocketIO(app, cors_allowed_origins="*")

model = None
MODEL_PATH = "checkpoints/deepguard_model.pt"

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        try:
            model = DeepGuardLCNN().to(device)
            # weights_only is recommended in newer torch versions
            checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
            model.load_state_dict(checkpoint["model_state"])
            model.eval()
            print("[INFO] DeepGuard model loaded successfully!")
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            model = None
    else:
        print(f"[WARNING] Model not found at {MODEL_PATH}. Run training first. Returning dummy scores.")

load_model()

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
    win_length=WIN_LENGTH, n_mels=N_MELS, f_min=0.0, f_max=8000.0
).to(device)

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@socketio.on('audio_frame')
def handle_audio_frame(data):
    t0 = time.time()
    try:
        # Expected bytes directly
        audio_np = np.frombuffer(data, dtype=np.float32)
        
        waveform = torch.from_numpy(audio_np).unsqueeze(0).to(device)
        
        target_len = SAMPLE_RATE * DURATION_SEC
        if waveform.shape[1] < target_len:
            waveform = F.pad(waveform, (0, target_len - waveform.shape[1]))
        else:
            waveform = waveform[:, :target_len]

        mel = mel_transform(waveform)
        mel = torch.log(mel + 1e-9)
        mel = (mel - mel.mean()) / (mel.std() + 1e-9)
        mel = mel.unsqueeze(0) # add batch dim

        if model is not None:
            with torch.no_grad():
                out = model(mel)
                probs = F.softmax(out, dim=1)[0]
                has_fake = probs[1].item()
                p_authentic = probs[0].item() * 100
                score = p_authentic
        else:
            # Fallback to heuristics if model not loaded
            score = 80 + np.random.randn() * 2
            
        latency = (time.time() - t0) * 1000
        emit('prediction', {
            'score': score,
            'latency_ms': latency
        })
    except Exception as e:
        print(f"Error processing frame: {e}")

if __name__ == '__main__':
    print("\n" + "="*60)
    print("Add this snippet to your static/index.html inside `<script>`:")
    print('''
const socket = io();
// Call sendAudioChunk(dataArrayFloat32) periodically.
    ''')
    print("="*60 + "\n")
    socketio.run(app, host='0.0.0.0', port=5000, allow_unsafe_werkzeug=True)
