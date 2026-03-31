# server.py
from fastapi import FastAPI, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import torch.nn.functional as F
import uvicorn
import os, time, json, subprocess
import scipy.io.wavfile
import numpy as np
from pathlib import Path
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)
from backend.transformer_model import MusicTransformer
from backend.midi_io import MidiCodec
from backend.prompt_semantics import normalize_prompt
from backend.music_rules import get_allowed_midi_notes, GENRE_RULES
from backend.mix_master import postprocess
from backend import self_learning

MODEL_DIR = "backend/checkpoints"
SOUNDFONT_PATH = "backend/studio.sf2"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

app = FastAPI(title="AI Music Studio ")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

codec = MidiCodec()
base_vocab = 389
bpe_merges = {}
vocab_size = base_vocab

# BPE Sözlüğünü Yükle
bpe_path = os.path.join(MODEL_DIR, "bpe_merges.json")
if os.path.exists(bpe_path):
    with open(bpe_path, "r") as f:
        bpe_merges = json.load(f)
        vocab_size = base_vocab + len(bpe_merges)

model = MusicTransformer(vocab_size=vocab_size, d_model=768, n_head=12, num_layers=12, dim_ff=3072, device=DEVICE)
current_loaded_ckpt = None


def load_model(ckpt_name):
    global current_loaded_ckpt
    path = os.path.join(MODEL_DIR, ckpt_name)
    if os.path.exists(path):
        sd = torch.load(path, map_location=DEVICE)
        model.load_state_dict(sd.get("model", sd), strict=False)
        model.eval()
        current_loaded_ckpt = ckpt_name
        return True
    return False


if [f for f in os.listdir(MODEL_DIR) if f.endswith(".ckpt")]:
    load_model([f for f in os.listdir(MODEL_DIR) if f.endswith(".ckpt")][0])


class GenRequest(BaseModel):
    checkpoint: str;
    prompt: str;
    duration_sec: int


# --- BPE ÇÖZÜCÜ VE RÖNTGEN ---
def get_base_notes_from_bpe(token_id):
    """Bir BPE kelimesinin içindeki en alt seviye ham notaları bulur"""
    token_str = str(token_id)
    if token_str in bpe_merges:
        return get_base_notes_from_bpe(bpe_merges[token_str][0]) + get_base_notes_from_bpe(bpe_merges[token_str][1])
    return [token_id]


def decode_bpe_sequence(token_list):
    """Üretilen şarkıyı MIDI'nin anlayacağı ham listeye çevirir"""
    decoded = []
    for t in token_list:
        decoded.extend(get_base_notes_from_bpe(t))
    return decoded


@app.post("/generate")
def generate_music(req: GenRequest):
    start_time = time.time()
    if req.checkpoint != current_loaded_ckpt: load_model(req.checkpoint)

    tags = normalize_prompt(req.prompt)
    genre = tags.genre.capitalize()
    tempo = GENRE_RULES.get(genre, GENRE_RULES["Pop"])["tempo_range"][0] + tags.tempo_bias
    allowed_notes = get_allowed_midi_notes(genre)

    # Akıllı BPE Maskeleme
    note_mask = torch.ones(vocab_size, dtype=torch.bool, device=DEVICE)
    for i in range(vocab_size):
        base_tokens = get_base_notes_from_bpe(i)
        is_safe = True
        for bt in base_tokens:
            if codec.START_NOTE_ON <= bt < codec.START_NOTE_ON + 128:
                actual_note = bt - codec.START_NOTE_ON
                if actual_note not in allowed_notes:
                    is_safe = False
                    break
        if is_safe:
            note_mask[i] = False

    x = torch.tensor([[codec.START_NOTE_ON + 60]], dtype=torch.long).to(DEVICE)
    generated = []
    gen_len = req.duration_sec * 30

    with torch.no_grad():
        for i in range(gen_len):
            logits, _ = model(x[:, -1024:])
            next_logits = logits[0, -1, :] / 0.85
            next_logits[note_mask] = -float('Inf')

            probs = F.softmax(next_logits, dim=-1)
            token = torch.multinomial(probs, 1).item()
            if token == codec.EOS_ID: break

            generated.append(token)
            x = torch.cat([x, torch.tensor([[token]], device=DEVICE)], dim=1)

    # Üretilen sıkıştırılmış müziği MidiCodec için açıyoruz!
    final_raw_tokens = decode_bpe_sequence(generated)

    fid = int(time.time())
    midi_path = f"public/tracks/t_{fid}.mid"
    wav_path = f"public/tracks/res_{fid}.wav"

    codec.tokens_to_midi(final_raw_tokens, midi_path, genre=genre, tempo=tempo)
    subprocess.run(["fluidsynth", "-ni", "-F", wav_path, "-r", "44100", SOUNDFONT_PATH, midi_path], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    sr, y = scipy.io.wavfile.read(wav_path)
    if y.dtype == np.int16: y = y.astype(np.float32) / 32768.0
    y_m = postprocess(y, sr)
    scipy.io.wavfile.write(wav_path, sr, (y_m * 32767).astype(np.int16))

    return {"status": "success", "file": f"/tracks/res_{fid}.wav", "genre": genre}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8787, access_log=False)