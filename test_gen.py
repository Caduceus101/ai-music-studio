import torch
import torch.nn.functional as F
import json
import os
import time
import subprocess
import scipy.io.wavfile
import numpy as np
from backend.transformer_model import MusicTransformer
from backend.midi_io import MidiCodec
from backend.mix_master import postprocess

# --- KONFİGÜRASYON ---
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CKPT_PATH = "backend/checkpoints/mt.ckpt"
BPE_PATH = "backend/checkpoints/bpe_merges.json"
SF2_PATH = "backend/studio.sf2"

# --- 1. SÖZLÜĞÜ HAZIRLA ---
base_vocab = 389
bpe_merges = {}
if os.path.exists(BPE_PATH):
    with open(BPE_PATH, "r") as f:
        bpe_merges = json.load(f)

vocab_size = base_vocab + len(bpe_merges)
print(f"[*] Yeni Stüdyo Yükleniyor... Sözlük Boyutu: {vocab_size} | Cihaz: {DEVICE}")


def get_base_notes_from_bpe(token_id):
    token_str = str(token_id)
    if token_str in bpe_merges:
        return get_base_notes_from_bpe(bpe_merges[token_str][0]) + get_base_notes_from_bpe(bpe_merges[token_str][1])
    return [token_id]


def decode_bpe_sequence(token_list):
    decoded = []
    for t in token_list:
        decoded.extend(get_base_notes_from_bpe(t))
    return decoded


# --- 2. 2.0 LOSS DEĞERİNE SAHİP BEYNİ YÜKLE ---
model = MusicTransformer(vocab_size=vocab_size, device=DEVICE)
if os.path.exists(CKPT_PATH):
    sd = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(sd.get("model", sd), strict=False)
    print(f"[*] Zeka Devreye Alındı! (Kayıtlı Adım: {sd.get('step', '?')})")
else:
    print("[X] Hata: Checkpoint bulunamadı!")
    exit()

model.eval()
codec = MidiCodec()

# --- 3. AKILLI ÜRETİM (Sessizlik Korumalı) ---
duration_sec = 90
gen_len = duration_sec * 32

print(f"\n🎵 1.5 Dakikalık Yeni Beste  Üretiliyor...")
x = torch.tensor([[codec.START_NOTE_ON + 60]], dtype=torch.long).to(DEVICE)
generated = []

start_time = time.time()
consecutive_time_shifts = 0

with torch.no_grad():
    for i in range(gen_len):
        logits, _ = model(x[:, -1024:])

        # Sıcaklık 0.88 - Ne çok sıkıcı ne de çok saçma, tam kararında bir yaratıcılık
        next_logits = logits[0, -1, :] / 0.88

        # İlk 15 saniye bitiş yasak
        if i < 450:
            next_logits[codec.EOS_ID] = -float('Inf')

        probs = F.softmax(next_logits, dim=-1)
        token = torch.multinomial(probs, 1).item()

        # Sessizlik dedektörü
        if codec.START_TIME <= token < (codec.START_TIME + 100):
            consecutive_time_shifts += 1
        else:
            consecutive_time_shifts = 0

        if consecutive_time_shifts > 15:
            print(f"\n[!] Yapay zeka doğal bir bitiş/sessizlik yaptı. Üretim durduruluyor.")
            break

        if token == codec.EOS_ID:
            print(f"\n[!] Şarkı sonuna başarıyla ulaştı.")
            break

        generated.append(token)
        x = torch.cat([x, torch.tensor([[token]], device=DEVICE)], dim=1)

        if (i + 1) % 100 == 0:
            print(f"   -> [{i + 1}/{gen_len}] Token işlendi...", end="\r")

# --- 4. RENDER VE KAYIT ---
final_raw_tokens = decode_bpe_sequence(generated)
os.makedirs("test_outputs", exist_ok=True)
fid = int(time.time())
midi_path = f"test_outputs/yeni_beste_{fid}.mid"
wav_path = f"test_outputs/yeni_beste_{fid}.wav"

# Şimdilik Pop türü parametresiyle gönderiyoruz
codec.tokens_to_midi(final_raw_tokens, midi_path, genre="Pop", tempo=115)

if os.path.exists(SF2_PATH):
    print(f"\n\n Sese (WAV) dönüştürülüyor...")
    subprocess.run(["fluidsynth", "-ni", "-F", wav_path, "-r", "44100", SF2_PATH, midi_path],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    sr, y = scipy.io.wavfile.read(wav_path)
    if y.dtype == np.int16: y = y.astype(np.float32) / 32768.0
    y_m = postprocess(y, sr)
    scipy.io.wavfile.write(wav_path, sr, (y_m * 32767).astype(np.int16))

    print(f" İşlem Tamam! Toplam Süre: {int(time.time() - start_time)}s")
    print(f" Dosya: {wav_path}")