# DeepGuard — Real-Time Deepfake Audio Detection
## College Project — Complete Setup Guide

---

## Project Structure

```
deepguard/
├── train_deepfake_detector.py   # PyTorch training script
├── app.py                       # Flask + WebSocket backend
├── requirements.txt             # Python dependencies
├── static/
│   └── index.html               # Frontend (copy deepfake-audio-detector.html here)
└── checkpoints/
    ├── deepguard_model.pt       # Trained model (generated after training)
    └── deepguard_model.onnx     # ONNX export (for browser inference)
```

---

## Step 1 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 2 — Download ASVspoof 2019 Dataset

1. Go to: https://datashare.ed.ac.uk/handle/10283/3336
2. Download **ASVspoof2019_LA_train.zip**, **ASVspoof2019_LA_dev.zip**, and the protocol file
3. Extract to a folder called `LA/` in the project root
4. Edit `DATA_ROOT = "./LA"` in `train_deepfake_detector.py` if needed

Expected folder structure:
```
LA/
├── ASVspoof2019_LA_cm_protocols/
│   ├── ASVspoof2019.LA.cm.train.trn.txt
│   ├── ASVspoof2019.LA.cm.dev.trl.txt
│   └── ASVspoof2019.LA.cm.eval.trl.txt
├── ASVspoof2019_LA_train/flac/
├── ASVspoof2019_LA_dev/flac/
└── ASVspoof2019_LA_eval/flac/
```

---

## Step 3 — Train the Model

```bash
python train_deepfake_detector.py
```

Training takes ~2-4 hours on a GPU, ~8-12 hours on CPU.
Expected results: **Dev EER ~5-8%** (state-of-art is ~1-2% with larger models).

Outputs saved to `checkpoints/`:
- `deepguard_model.pt`   → full PyTorch model
- `deepguard_model.onnx` → browser-ready model

---

## Step 4 — Run the Backend

```bash
python app.py
```

Server starts at `http://localhost:5000`

---

## Step 5 — Connect Frontend to Backend

Copy `deepfake-audio-detector.html` to `static/index.html`, then add
the browser integration snippet that `app.py` prints on startup.

Or run the frontend standalone (it works without the backend using
built-in heuristic analysis).

---

## Architecture Overview

```
Browser (microphone)
    │
    │ ScriptProcessorNode (4096-sample chunks)
    │ Float32Array → base64 → WebSocket
    ▼
Flask + SocketIO Backend (app.py)
    │
    │ Resample 44100 → 16000 Hz
    │ Compute log mel-spectrogram (80 bands)
    │ Normalize per sample
    ▼
DeepGuard LCNN Model
    │ Input:  (1, 1, 80, 401) — log mel
    │ LCNN blocks + MaxFeatureMap activations
    │ GlobalAvgPool → Linear → softmax
    │ Output: [p_authentic, p_synthetic]
    ▼
WebSocket → Browser
    { score, label, p_authentic, p_synthetic, confidence, latency_ms }
```

---

## Key Concepts for Viva / Report

### Why LCNN?
Light CNN uses MaxFeatureMap (MFM) activation instead of ReLU.
MFM selects the max across channel pairs, suppressing noise and
improving generalization on unseen attack types.

### What makes deepfake audio detectable?
| Feature              | Real Voice         | TTS / VC Deepfake     |
|----------------------|--------------------|-----------------------|
| Spectral flatness    | Low (0.02–0.08)    | High (0.15–0.40)      |
| Pitch jitter         | Natural (0.1–0.3)  | Suppressed (0.01–0.05)|
| MFCC variance        | High               | Unnaturally smooth    |
| Harmonic structure   | Irregular          | Too regular           |
| Breathing/noise      | Present            | Often absent          |

### EER (Equal Error Rate)
The standard metric for anti-spoofing.
EER = the operating point where False Accept Rate = False Reject Rate.
Lower EER = better. Human-level EER ≈ 0%, random = 50%.

### ASVspoof 2019 Attack Types
- **A01-A06**: Text-to-Speech (Griffin-Lim, WaveNet, SampleRNN, etc.)
- **A07-A13**: Voice Conversion (spectral mapping, i-vector, etc.)
- **A14-A19**: Hybrid (TTS + VC combined)

---

## References

1. Wu, Z. et al. (2015). ASVspoof: The automatic speaker verification
   spoofing and countermeasures challenge.
2. Wu, X. et al. (2018). Light CNN for deep face representation.
   (adapted for audio)
3. Todisco, M. et al. (2019). ASVspoof 2019: Future horizons in
   spoofed and fake audio detection.
4. Tak, H. et al. (2021). End-to-end anti-spoofing with RawNet2.
