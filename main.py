import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

# ------------------------------------------------------------------ #
# Graceful imports for optional audio dependencies
# ------------------------------------------------------------------ #
try:
    import librosa
    LIBROSA_OK = True
except Exception:
    LIBROSA_OK = False

# ------------------------------------------------------------------ #
# Constants
# ------------------------------------------------------------------ #
SPEAKERS     = ["Speaker_A", "Speaker_B", "Speaker_C", "Speaker_D", "Speaker_E"]
SR           = 22050
DURATION     = 2.0  # seconds
N_MFCC       = 20
N_SAMPLES_PER_SPEAKER = 120

# ------------------------------------------------------------------ #
# Speaker Audio Synthesis Model (Source-Filter Simulation)
# ------------------------------------------------------------------ #
def synthesize_speaker_wave(speaker_name, duration=DURATION, sr=SR, rng=None):
    if rng is None:
        rng = np.random.RandomState()
        
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # Speaker-specific physical voice parameters
    if speaker_name == "Speaker_A":    # Deep Male
        f0 = 90.0
        formants = [500.0, 1500.0, 2500.0]
        vibrato_rate = 5.5
        vibrato_amp = 3.0
        noise_level = 0.05
    elif speaker_name == "Speaker_B":  # Mid-pitched Male/Female
        f0 = 150.0
        formants = [800.0, 2000.0, 2800.0]
        vibrato_rate = 6.0
        vibrato_amp = 5.0
        noise_level = 0.03
    elif speaker_name == "Speaker_C":  # High-pitched Female
        f0 = 210.0
        formants = [1000.0, 2400.0, 3200.0]
        vibrato_rate = 7.0
        vibrato_amp = 8.0
        noise_level = 0.04
    elif speaker_name == "Speaker_D":  # Breathy / Raspy Low Male
        f0 = 120.0
        formants = [600.0, 1800.0, 2600.0]
        vibrato_rate = 4.5
        vibrato_amp = 4.0
        noise_level = 0.18             # High whisper/aspiration noise
    else:                              # Speaker_E: High-pitched expressive
        f0 = 270.0
        formants = [1200.0, 2800.0, 3600.0]
        vibrato_rate = 8.0
        vibrato_amp = 15.0             # Highly modulation-heavy vibrato
        noise_level = 0.02

    # Add modulation parameters (慢速语调 + 快速颤音)
    intonation = 8.0 * np.sin(2.0 * np.pi * 0.7 * t)
    vibrato = vibrato_amp * np.sin(2.0 * np.pi * vibrato_rate * t)
    inst_freq = f0 + intonation + vibrato
    
    # Integrate frequency to get phase
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / sr
    
    # Generate source harmonics
    signal = np.zeros_like(t)
    max_harmonic = min(int((sr / 2) // f0), 25)
    
    for k in range(1, max_harmonic + 1):
        freq_k = k * f0
        # Envelope weighting around resonant formants
        envelope = 0.0
        for f_c in formants:
            sigma = 160.0
            envelope += np.exp(-((freq_k - f_c) ** 2) / (2.0 * (sigma ** 2)))
            
        amp = (1.0 / k) * envelope
        signal += amp * np.sin(k * phase)

    # Vowel-like envelope amplitude modulation (syllables)
    modulation = 0.4 * (1.6 + np.sin(2.0 * np.pi * 2.5 * t) * np.cos(2.0 * np.pi * 0.8 * t))
    signal *= modulation
    
    # Add breathiness high-pass filtered noise
    noise = rng.normal(0, noise_level, len(t))
    noise = np.convolve(noise, [1.0, -0.92], mode='same')
    signal += noise

    # Rescale amplitude
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal /= peak
        
    return signal.astype(np.float32)

# ------------------------------------------------------------------ #
# Frame-based MFCC Sequence Extractor (Pure-Numpy)
# ------------------------------------------------------------------ #
def extract_mfcc_numpy(signal, sr=SR, n_mfcc=N_MFCC):
    frame_len = int(0.025 * sr)
    hop_len   = int(0.010 * sr)
    n_fft     = 512
    n_filters = 40
    pre_emph  = 0.97
    
    # 1. Pre-emphasis
    emph = np.concatenate([[signal[0]], signal[1:] - pre_emph * signal[:-1]])
    
    # 2. Framing
    n_frm  = 1 + (len(emph) - frame_len) // hop_len
    if n_frm <= 0:
        return np.zeros((1, n_mfcc), dtype=np.float32)
        
    frames = np.stack([emph[i*hop_len : i*hop_len+frame_len] * np.hamming(frame_len)
                       for i in range(n_frm)])
                       
    # 3. Power Spectrum
    pow_sp = np.abs(np.fft.rfft(frames, n=n_fft)) ** 2
    
    # 4. Mel Filterbank
    def hz2mel(h): return 2595.0 * np.log10(1.0 + h / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    
    mel_pts = np.linspace(hz2mel(0.0), hz2mel(sr / 2.0), n_filters + 2)
    hz_pts  = mel2hz(mel_pts)
    bins    = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    
    fb = np.zeros((n_filters, n_fft // 2 + 1))
    for m in range(1, n_filters + 1):
        lo, cen, hi = bins[m-1], bins[m], bins[m+1]
        for k in range(lo, cen):
            if cen > lo: fb[m-1, k] = (k - lo) / (cen - lo)
        for k in range(cen, hi):
            if hi > cen: fb[m-1, k] = (hi - k) / (hi - cen)
            
    # Apply filterbank
    mel_sp = np.dot(pow_sp, fb.T)
    mel_sp = np.where(mel_sp == 0, 1e-10, mel_sp)
    log_ml = np.log(mel_sp)
    
    # 5. Discrete Cosine Transform (DCT-II Orthonormal)
    N   = log_ml.shape[1]
    k   = np.arange(n_mfcc, dtype=np.float64)
    n   = np.arange(N, dtype=np.float64)
    cos = np.cos(np.pi * k[:, None] * (2.0 * n[None, :] + 1) / (2.0 * N))
    out = np.dot(log_ml, cos.T)
    out[:, 0]  *= np.sqrt(1.0 / (4.0 * N))
    out[:, 1:] *= np.sqrt(1.0 / (2.0 * N))
    
    return out.astype(np.float32)

# ------------------------------------------------------------------ #
# Unified Feature Extraction Wrapper
# ------------------------------------------------------------------ #
def extract_mfcc_sequence(signal, sr=SR, n_mfcc=N_MFCC):
    if LIBROSA_OK:
        # Match hop size of 10ms (220 samples at 22050 Hz)
        mfccs = librosa.feature.mfcc(y=signal.astype(np.float32), sr=sr, n_mfcc=n_mfcc,
                                     n_fft=512, hop_length=220)
        return mfccs.T.astype(np.float32)
    else:
        return extract_mfcc_numpy(signal, sr=sr, n_mfcc=n_mfcc)

# ------------------------------------------------------------------ #
# Main Entry Point
# ------------------------------------------------------------------ #
def main():
    print("====================================================")
    print("Project 56: Speaker Identification using MFCC + LSTM")
    print("====================================================")
    print(f"  librosa     : {'available' if LIBROSA_OK else 'NOT installed (using Numpy fallback)'}\n")

    # 1. Synthesize Speaker Database
    print("Step 1: Synthesizing speaker database & extracting sequential MFCCs...")
    rng = np.random.RandomState(42)
    audio_data, labels = [], []
    
    for s_idx, speaker in enumerate(SPEAKERS):
        for _ in range(N_SAMPLES_PER_SPEAKER):
            # Synthesize wave with random variation in duration / volume
            sig = synthesize_speaker_wave(speaker, duration=DURATION, rng=rng)
            # Add random scaling
            sig *= rng.uniform(0.7, 1.0)
            
            audio_data.append(sig)
            labels.append(s_idx)
            
    # Extract sequential features: shape will be (samples, timesteps, n_mfcc)
    temp_feat = extract_mfcc_sequence(audio_data[0])
    time_steps = temp_feat.shape[0]
    
    X = np.zeros((len(audio_data), time_steps, N_MFCC), dtype=np.float32)
    for idx, wave in enumerate(audio_data):
        feat = extract_mfcc_sequence(wave)
        # Handle tiny shape differences if hop rounding shifts
        min_steps = min(time_steps, feat.shape[0])
        X[idx, :min_steps, :] = feat[:min_steps, :]
        
    y = np.array(labels, dtype=np.int32)
    print(f"  Feature sequence tensor: {X.shape}")
    print(f"  Total speakers          : {len(SPEAKERS)}\n")

    # 2. Train/Val/Test Split
    def strat_split(X_data, y_data, ratio, seed):
        rng_split = np.random.RandomState(seed)
        tr_idx, te_idx = [], []
        for c in np.unique(y_data):
            idx = rng_split.permutation(np.where(y_data == c)[0])
            n = max(1, int(len(idx) * ratio))
            te_idx.extend(idx[:n])
            tr_idx.extend(idx[n:])
        return X_data[tr_idx], X_data[te_idx], y_data[tr_idx], y_data[te_idx]

    X_tv, X_test, y_tv, y_test = strat_split(X, y, 0.20, 101)
    X_train, X_val, y_train, y_val = strat_split(X_tv, y_tv, 0.15, 202)
    
    # 3. Sequential Normalization (along frame axis)
    mean_val = X_train.mean(axis=(0, 1), keepdims=True)
    std_val  = X_train.std(axis=(0, 1), keepdims=True)
    std_val  = np.where(std_val == 0, 1.0, std_val)
    
    X_train = (X_train - mean_val) / std_val
    X_val   = (X_val - mean_val) / std_val
    X_test  = (X_test - mean_val) / std_val
    
    print(f"Splits: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}\n")

    # 4. Build & Train LSTM Network
    print("Step 2: Defining and compiling the LSTM Classifier...")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(time_steps, N_MFCC)),
        tf.keras.layers.LSTM(64, return_sequences=False, dropout=0.2, recurrent_dropout=0.2),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(len(SPEAKERS), activation='softmax')
    ], name="SpeakerIdentificationLSTM")
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    model.summary()

    EPOCHS, BATCH_SIZE = 25, 32
    print(f"\nStep 3: Training model for {EPOCHS} epochs...")
    history = model.fit(X_train, y_train,
                        epochs=EPOCHS,
                        batch_size=BATCH_SIZE,
                        validation_data=(X_val, y_val),
                        shuffle=True,
                        verbose=1)

    # Save model
    model.save("speaker_lstm_model.keras")
    print("\n[OK] Model saved as 'speaker_lstm_model.keras'")

    # Evaluate model
    _, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print(f"[OK] Evaluation Test Accuracy: {test_acc*100:.1f}%\n")

    # 5. Generate Speaker Diagnostic Heatmaps and Plots
    print("Step 4: Creating analysis dashboard...")
    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.30)

    # ── Panel 1: Accuracy & Loss Curves ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(history.history['accuracy'], color='#3498db', linewidth=2, label='Train Acc')
    ax1.plot(history.history['val_accuracy'], color='#2ecc71', linewidth=2, label='Val Acc')
    ax1.axhline(test_acc, color='#e74c3c', linestyle='--', label=f'Test Acc: {test_acc*100:.1f}%')
    ax1.set_title("Model Accuracy Convergence", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend(fontsize=9, loc='lower right')
    ax1.grid(True, linestyle='--', alpha=0.5)

    # ── Panel 2: Confusion Matrix ──
    ax2 = fig.add_subplot(gs[0, 1])
    cm = np.zeros((len(SPEAKERS), len(SPEAKERS)), dtype=np.int32)
    for true, pred in zip(y_test, y_pred):
        cm[true, pred] += 1
        
    im = ax2.imshow(cm, cmap='Blues', interpolation='nearest')
    ax2.set_title("Test Confusion Matrix", fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax2)
    tick_marks = np.arange(len(SPEAKERS))
    ax2.set_xticks(tick_marks)
    ax2.set_xticklabels(SPEAKERS, rotation=20, ha='right', fontsize=9)
    ax2.set_yticks(tick_marks)
    ax2.set_yticklabels(SPEAKERS, fontsize=9)
    ax2.set_xlabel('Predicted Speaker', fontweight='bold')
    ax2.set_ylabel('True Speaker', fontweight='bold')
    
    # Annotate CM numbers
    for i in range(len(SPEAKERS)):
        for j in range(len(SPEAKERS)):
            color = "white" if cm[i, j] > np.max(cm)/2 else "black"
            ax2.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center", color=color, fontweight='bold')

    # ── Panel 3: Speaker MFCC Sequences Comparison ──
    ax3 = fig.add_subplot(gs[1, 0])
    # Extract one sample from Speaker A and Speaker C (deep vs high pitch)
    sample_a = X_test[y_test == 0][0].T  # shape (N_MFCC, TimeSteps)
    sample_c = X_test[y_test == 2][0].T  # shape (N_MFCC, TimeSteps)
    
    # Stack them side by side with a spacer to show comparison
    separator = np.zeros((N_MFCC, 15))
    visual_grid = np.hstack([sample_a, separator, sample_c])
    
    im3 = ax3.imshow(visual_grid, aspect='auto', cmap='magma', origin='lower')
    ax3.set_title("Sequence MFCC Signatures (Speaker A vs Speaker C)", fontsize=12, fontweight='bold')
    ax3.set_xlabel("Time Frame Step")
    ax3.set_ylabel("MFCC Coefficient Index")
    
    # Add markings for start/end
    ax3.text(sample_a.shape[1] / 2, -1.8, "Speaker A (Deep)", ha='center', color='#3498db', fontsize=9, fontweight='bold')
    ax3.text(sample_a.shape[1] + 15 + sample_c.shape[1] / 2, -1.8, "Speaker C (Bright)", ha='center', color='#2ecc71', fontsize=9, fontweight='bold')
    ax3.axvline(sample_a.shape[1], color='white', linestyle=':')
    ax3.axvline(sample_a.shape[1] + 15, color='white', linestyle=':')

    # ── Panel 4: Sequential LSTM Inference Architecture Flow chart ──
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    ax4.set_xlim(0, 10)
    ax4.set_ylim(0, 10)
    ax4.set_title("LSTM Recurrent Sequence Processing", fontsize=12, fontweight='bold')

    # Draw boxes for sequence workflow
    boxes = [
        (5.0, 9.0, "Input Audio", "2.0s Clip @ 22050 Hz", "#34495e"),
        (5.0, 6.8, "MFCC Sequence Extractor", f"[{time_steps} frames x {N_MFCC} coefficients]", "#2980b9"),
        (5.0, 4.6, "LSTM Recurrent Encoder", "64 units (Temporal Memory)", "#8e44ad"),
        (5.0, 2.4, "Dense Classification Head", "Softmax Probability Projection", "#27ae60"),
        (5.0, 0.4, "Speaker ID Output", "Class index [A, B, C, D, or E]", "#d35400")
    ]
    for x, y_coord, title, desc, color in boxes:
        ax4.add_patch(mpatches.FancyBboxPatch(
            (x - 3.8, y_coord - 0.7), 7.6, 1.4,
            boxstyle="round,pad=0.08", facecolor=color, alpha=0.15, edgecolor=color, linewidth=2.0))
        ax4.text(x, y_coord + 0.15, title, ha='center', va='center', fontsize=10.5, color=color, fontweight='bold')
        ax4.text(x, y_coord - 0.35, desc, ha='center', va='center', fontsize=8.5, color='#444444')
        if y_coord > 1.0:
            ax4.annotate('', xy=(x, y_coord - 0.78), xytext=(x, y_coord - 1.58),
                         arrowprops=dict(arrowstyle="->", color="#95a5a6", lw=2.0))

    fig.suptitle("Project 56: Speaker Identification Analysis Dashboard\n"
                 f"LSTM Classification Model  |  Test Set Accuracy: {test_acc*100:.1f}%",
                 fontsize=14, fontweight='bold', color='#2c3e50')
                 
    output_filename = "speaker_identification_results.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"[OK] Evaluation dashboard saved as '{output_filename}'")
    print("====================================================")


if __name__ == "__main__":
    main()
