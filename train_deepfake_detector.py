"""
DeepGuard — Deepfake Audio Detection Model Trainer (v2)
=========================================================
Supports 3 dataset options — pick whichever works for you:

  OPTION A: ASVspoof 2019 from Hugging Face  ← EASIEST, no login
  OPTION B: WaveFake from Zenodo             ← Best for college project
  OPTION C: Synthetic demo dataset           ← Zero download, instant

INSTALL:
  pip install -r requirements.txt

RUN:
  python train_deepfake_detector.py
  (The script will ask which dataset you want)
"""

import os, sys, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve
import torchaudio

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DATASET_OPTION = "C"   # Set "A", "B", or "C" to skip the prompt at runtime

SAMPLE_RATE   = 16000
DURATION_SEC  = 3
N_MELS        = 80
N_FFT         = 512
HOP_LENGTH    = 160
WIN_LENGTH    = 400
BATCH_SIZE    = 32
EPOCHS        = 20
LR            = 1e-4
WEIGHT_DECAY  = 1e-4
NUM_WORKERS   = 0       # set to 4 on Linux/Mac with plenty of RAM
SEED          = 42
SAVE_DIR      = "./checkpoints"
MODEL_OUT     = "deepguard_model.pt"
ONNX_OUT      = "deepguard_model.onnx"

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n{'='*60}\nDeepGuard Training Script v2\nDevice: {device}\n{'='*60}\n")
os.makedirs(SAVE_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# OPTION A — ASVspoof 2019 via Hugging Face (EASIEST)
# ─────────────────────────────────────────────────────────────────────────────
def load_option_a():
    """Downloads ASVspoof 2019 LA directly from Hugging Face. No login needed."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("Installing huggingface datasets...")
        os.system(f"{sys.executable} -m pip install datasets")
        from datasets import load_dataset

    print("Downloading ASVspoof 2019 from Hugging Face (~5GB, cached after first run)...")
    ds = load_dataset("LanceaKing/asvspoof2019", "LA", trust_remote_code=True)

    samples = []
    for split_name in ds:
        for item in ds[split_name]:
            audio = item["audio"]
            arr   = np.array(audio["array"], dtype=np.float32)
            sr    = audio["sampling_rate"]
            label = 0 if item.get("key", 0) == 1 else 1   # 0=real, 1=fake
            samples.append((arr, sr, label))

    print(f"Loaded {len(samples)} samples from Hugging Face")
    return samples, "hf"


# ─────────────────────────────────────────────────────────────────────────────
# OPTION B — WaveFake + LJSpeech
# ─────────────────────────────────────────────────────────────────────────────
def load_option_b():
    """
    Real audio: LJSpeech (Keith Ito, ~2.6GB)
    Fake audio: WaveFake (Zenodo, 104k clips, ~17GB total — we download partial)
    """
    import urllib.request, tarfile, zipfile

    os.makedirs("./data/real", exist_ok=True)
    os.makedirs("./data/fake", exist_ok=True)

    # LJSpeech
    lj_dir = "./data/LJSpeech-1.1/wavs"
    if not os.path.exists(lj_dir):
        print("Downloading LJSpeech (real voices, ~2.6GB)...")
        url = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
        tar = "./data/LJSpeech-1.1.tar.bz2"
        urllib.request.urlretrieve(url, tar,
            reporthook=lambda c,bs,ts: print(f"\r  {min(c*bs,ts)/ts*100:.0f}%", end="") if ts>0 else None)
        print("\nExtracting...")
        with tarfile.open(tar, "r:bz2") as t:
            t.extractall("./data")
        os.remove(tar)
    else:
        print(f"LJSpeech already at {lj_dir}")

    # WaveFake — download just the ljspeech_full_band_melgan subset (~1.2GB)
    wf_sub = "./data/wavefake_ljspeech_melgan"
    if not os.path.exists(wf_sub):
        print("\nDownloading WaveFake subset (fake voices, ~1.2GB)...")
        print("Full WaveFake is at: https://zenodo.org/records/5642694")
        url = "https://zenodo.org/records/5642694/files/ljspeech_full_band_melgan.zip"
        zp  = "./data/wavefake_sub.zip"
        urllib.request.urlretrieve(url, zp,
            reporthook=lambda c,bs,ts: print(f"\r  {min(c*bs,ts)/ts*100:.0f}%", end="") if ts>0 else None)
        print("\nExtracting...")
        with zipfile.ZipFile(zp, "r") as z:
            z.extractall("./data/wavefake_ljspeech_melgan")
        os.remove(zp)
    else:
        print(f"WaveFake subset already at {wf_sub}")

    # Build sample list
    samples = []
    real_files = [os.path.join(lj_dir, f) for f in os.listdir(lj_dir) if f.endswith(".wav")]
    for f in real_files[:8000]:
        samples.append((f, 0))

    for root, _, files in os.walk(wf_sub):
        for f in files:
            if f.endswith(".wav"):
                samples.append((os.path.join(root, f), 1))

    random.shuffle(samples)
    n_real = sum(1 for _,l in samples if l==0)
    n_fake = sum(1 for _,l in samples if l==1)
    print(f"\nLoaded {len(samples)} samples | real={n_real} fake={n_fake}")
    return samples, "path"


# ─────────────────────────────────────────────────────────────────────────────
# OPTION C — Synthetic demo dataset (zero download)
# ─────────────────────────────────────────────────────────────────────────────
def load_option_c():
    """
    Generates 1000 synthetic samples on the fly.
    Real  = voiced noise with natural jitter and pauses
    Fake  = clean sine harmonics (unnaturally smooth, like TTS)
    Good enough to train and test the full pipeline.
    """
    print("\nGenerating synthetic demo dataset (no download)...")
    os.makedirs("./data/real", exist_ok=True)
    os.makedirs("./data/fake", exist_ok=True)

    sr = SAMPLE_RATE
    n  = sr * DURATION_SEC

    for i in range(600):
        t  = np.linspace(0, DURATION_SEC, n)
        f0 = random.uniform(90, 280)

        # Real: voiced harmonics + broadband noise + natural jitter
        jitter  = np.cumsum(np.random.randn(n) * 0.0008)
        harmonics = sum(
            (1/(k+1)) * np.sin(2*np.pi*f0*(k+1)*(t + jitter))
            for k in range(10)
        )
        noise  = np.random.randn(n) * 0.25
        audio  = (harmonics * 0.45 + noise * 0.12).astype(np.float32)
        # Random silence gaps (breath, pauses)
        for _ in range(random.randint(0, 3)):
            s = random.randint(0, n-n//8)
            audio[s:s+n//8] *= 0.02
        audio  = audio / (np.abs(audio).max() + 1e-9) * 0.7
        torchaudio.save(f"./data/real/real_{i:04d}.wav",
                        torch.from_numpy(audio).unsqueeze(0), sr)

        # Fake: perfectly clean sine (no jitter, minimal noise)
        f0 = random.uniform(170, 230)
        tones = sum((1/(k+1)) * np.sin(2*np.pi*f0*(k+1)*t) for k in range(7))
        tiny  = np.random.randn(n) * 0.003
        audio = (tones * 0.5 + tiny).astype(np.float32)
        audio = audio / (np.abs(audio).max() + 1e-9) * 0.7
        torchaudio.save(f"./data/fake/fake_{i:04d}.wav",
                        torch.from_numpy(audio).unsqueeze(0), sr)

    real_files = [(f"./data/real/real_{i:04d}.wav", 0) for i in range(600)]
    fake_files = [(f"./data/fake/fake_{i:04d}.wav", 1) for i in range(600)]
    samples = real_files + fake_files
    random.shuffle(samples)
    print(f"Generated 1200 samples (600 real, 600 fake)")
    return samples, "path"


# ─────────────────────────────────────────────────────────────────────────────
# DATASET CLASS
# ─────────────────────────────────────────────────────────────────────────────
class AudioDataset(Dataset):
    def __init__(self, samples, mode="path", augment=False):
        self.samples    = samples
        self.mode       = mode     # "path" or "hf"
        self.augment    = augment
        self.target_len = SAMPLE_RATE * DURATION_SEC
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH, n_mels=N_MELS, f_min=0.0, f_max=8000.0
        )

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]

        if self.mode == "hf":
            arr, sr, label = item
            waveform = torch.from_numpy(arr).unsqueeze(0)
        else:
            path, label = item
            try:
                waveform, sr = torchaudio.load(path)
            except Exception:
                waveform, sr = torch.zeros(1, self.target_len), SAMPLE_RATE

        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)

        waveform = waveform.mean(dim=0, keepdim=True)

        if waveform.shape[1] < self.target_len:
            waveform = F.pad(waveform, (0, self.target_len - waveform.shape[1]))
        else:
            waveform = waveform[:, :self.target_len]

        if self.augment:
            if random.random() < 0.5:
                waveform += torch.randn_like(waveform) * random.uniform(0.001, 0.008)
            if random.random() < 0.4:
                waveform *= random.uniform(0.6, 1.4)

        mel = self.mel_transform(waveform)
        mel = torch.log(mel + 1e-9)
        mel = (mel - mel.mean()) / (mel.std() + 1e-9)
        return mel, torch.tensor(label, dtype=torch.long)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────
class MaxFeatureMap(nn.Module):
    def forward(self, x):
        h = x.shape[1] // 2
        return torch.max(x[:, :h, ...], x[:, h:, ...])

class LCNNBlock(nn.Module):
    def __init__(self, ic, oc, k, stride=1, pad=0):
        super().__init__()
        self.conv = nn.Conv2d(ic, oc*2, k, stride=stride, padding=pad, bias=False)
        self.bn   = nn.BatchNorm2d(oc*2)
        self.mfm  = MaxFeatureMap()
    def forward(self, x): return self.mfm(self.bn(self.conv(x)))

class DeepGuardLCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            LCNNBlock(1, 32, 5, pad=2),  nn.MaxPool2d(2, 2),
            LCNNBlock(32, 48, 1),         LCNNBlock(48, 48, 3, pad=1), nn.MaxPool2d(2, 2),
            LCNNBlock(48, 64, 1),         LCNNBlock(64, 64, 3, pad=1), nn.MaxPool2d(2, 2),
            LCNNBlock(64, 96, 1),         LCNNBlock(96, 96, 3, pad=1), nn.MaxPool2d(2, 2),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(96, 128), MaxFeatureMap(), nn.Dropout(0.5), nn.Linear(64, 2)
        )
    def forward(self, x): return self.classifier(self.gap(self.features(x)))


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN / EVAL
# ─────────────────────────────────────────────────────────────────────────────
def compute_eer(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    return float(fpr[np.nanargmin(np.abs(fnr - fpr))] * 100)

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for i, (mel, labels) in enumerate(loader):
        mel, labels = mel.to(device), labels.to(device)
        optimizer.zero_grad()
        out  = model(mel)
        loss = criterion(out, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        loss_sum += loss.item() * labels.size(0)
        correct  += (out.argmax(1) == labels).sum().item()
        total    += labels.size(0)
        if (i+1) % 20 == 0:
            print(f"  [{i+1}/{len(loader)}] loss={loss_sum/total:.4f} acc={100*correct/total:.1f}%")
    return loss_sum/total, correct/total

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    labels_all, scores_all = [], []
    for mel, labels in loader:
        mel, labels = mel.to(device), labels.to(device)
        out  = model(mel)
        loss = criterion(out, labels)
        loss_sum += loss.item() * labels.size(0)
        correct  += (out.argmax(1) == labels).sum().item()
        total    += labels.size(0)
        probs = F.softmax(out, dim=1)[:,1]
        labels_all.extend(labels.cpu().numpy())
        scores_all.extend(probs.cpu().numpy())
    eer = compute_eer(labels_all, scores_all)
    auc = roc_auc_score(labels_all, scores_all) * 100
    return loss_sum/total, correct/total, eer, auc

def export_onnx(model, path):
    model.eval()
    t_steps = int(SAMPLE_RATE * DURATION_SEC / HOP_LENGTH) + 1
    dummy = torch.randn(1, 1, N_MELS, t_steps).to(device)
    torch.onnx.export(model, dummy, path, opset_version=12,
        input_names=["mel_spectrogram"], output_names=["logits"],
        dynamic_axes={"mel_spectrogram": {0:"batch",3:"time"}, "logits": {0:"batch"}})
    print(f"ONNX model → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    global DATASET_OPTION
    if DATASET_OPTION is None:
        print("Which dataset do you want?\n")
        print("  A) ASVspoof 2019 via Hugging Face   [~5GB auto-download, EASIEST ★]")
        print("  B) WaveFake + LJSpeech via Zenodo   [~4GB auto-download, BEST QUALITY]")
        print("  C) Synthetic demo (no download)     [instant, good for testing pipeline]\n")
        DATASET_OPTION = input("Enter A, B, or C: ").strip().upper()

    if DATASET_OPTION == "A":
        samples, mode = load_option_a()
    elif DATASET_OPTION == "B":
        samples, mode = load_option_b()
    else:
        samples, mode = load_option_c()

    # Split 85/15
    n_val    = max(100, int(len(samples) * 0.15))
    n_train  = len(samples) - n_val
    train_s, val_s = samples[:n_train], samples[n_train:]
    print(f"\nTrain: {len(train_s)}  |  Val: {len(val_s)}")

    train_ds = AudioDataset(train_s, mode=mode, augment=True)
    val_ds   = AudioDataset(val_s,   mode=mode, augment=False)
    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=device.type=="cuda")
    val_loader   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    model     = DeepGuardLCNN().to(device)
    n_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params:,}\n")

    # Weighted loss
    n_real = sum(1 for s in samples if (s[2] if len(s)==3 else s[1]) == 0)
    n_fake = len(samples) - n_real
    w = torch.tensor([len(samples)/max(2*n_real,1), len(samples)/max(2*n_fake,1)]).to(device)
    criterion = nn.CrossEntropyLoss(weight=w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_eer = 100.0
    print("Starting training...\n")

    for epoch in range(1, EPOCHS+1):
        t0 = time.time()
        print(f"-- Epoch {epoch}/{EPOCHS} -------------------------")
        tr_loss, tr_acc             = train_epoch(model, train_loader, optimizer, criterion)
        vl_loss, vl_acc, eer, auc   = evaluate(model, val_loader, criterion)
        scheduler.step()
        print(f"  Train: loss={tr_loss:.4f} acc={tr_acc*100:.1f}%")
        print(f"  Val  : loss={vl_loss:.4f} acc={vl_acc*100:.1f}%  EER={eer:.2f}%  AUC={auc:.1f}%  ({time.time()-t0:.0f}s)\n")

        if eer < best_eer:
            best_eer = eer
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "dev_eer": eer, "dev_auc": auc,
                "config": dict(sample_rate=SAMPLE_RATE, duration=DURATION_SEC,
                               n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
            }, os.path.join(SAVE_DIR, MODEL_OUT))
            print(f"  ✓ Best model saved (EER={best_eer:.2f}%) → {SAVE_DIR}/{MODEL_OUT}\n")

    print(f"\n{'='*60}")
    print(f"Done! Best Val EER: {best_eer:.2f}%")
    print(f"Model saved: {SAVE_DIR}/{MODEL_OUT}")
    print(f"{'='*60}\n")

    export_onnx(model, os.path.join(SAVE_DIR, ONNX_OUT))
    print("\nNext step: python app.py")


if __name__ == "__main__":
    main()
