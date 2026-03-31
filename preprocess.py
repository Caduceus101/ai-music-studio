# preprocess.py
import os
import json
import numpy as np
from collections import Counter
from pathlib import Path
import concurrent.futures
from backend.midi_io import MidiCodec

MIDI_DIR = "model_dataset/midi"
OUTPUT_BIN = "backend/checkpoints/dataset.bin"
OUTPUT_BPE = "backend/checkpoints/bpe_merges.json"
BASE_VOCAB = 389
NUM_MERGES = 200  # Sözlüğü ne kadar büyüteceğimiz (389 + 200 = 589 kelime olacak)


def process_single_midi(midi_path, codec):
    try:
        tokens = codec.midi_to_tokens(str(midi_path))
        if len(tokens) > 10:
            return tokens
    except:
        pass
    return []


def train_bpe(tokens, num_merges, base_vocab):
    print("\n BPE (Yapay Zeka Sözlüğü) Eğitiliyor... (Bu işlem biraz sürebilir)")
    merges = {}
    current_tokens = list(tokens)

    for i in range(num_merges):
        pairs = zip(current_tokens, current_tokens[1:])
        counts = Counter(pairs)
        if not counts: break

        best_pair = counts.most_common(1)[0][0]
        new_token_id = base_vocab + i
        merges[new_token_id] = [int(best_pair[0]), int(best_pair[1])]


        new_seq = []
        skip = False
        for j in range(len(current_tokens)):
            if skip:
                skip = False
                continue
            if j < len(current_tokens) - 1 and current_tokens[j] == best_pair[0] and current_tokens[j + 1] == best_pair[
                1]:
                new_seq.append(new_token_id)
                skip = True
            else:
                new_seq.append(current_tokens[j])

        current_tokens = new_seq
        if (i + 1) % 20 == 0:
            print(f"  -> {i + 1}/{num_merges} yeni kelime (akor/ritim) öğrenildi...")

    return current_tokens, merges


def run_preprocessing():
    codec = MidiCodec()
    midi_files = list(Path(MIDI_DIR).rglob("*.mid")) + list(Path(MIDI_DIR).rglob("*.midi"))
    print(f" Ön İşleme Başladı: {len(midi_files)} dosya taranıyor...")

    all_tokens = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(process_single_midi, f, codec) for f in midi_files]
        for i, future in enumerate(concurrent.futures.as_completed(futures)):
            result = future.result()
            if result: all_tokens.extend(result)
            if (i + 1) % 100 == 0:
                print(f"  -> {i + 1}/{len(midi_files)} dosya okundu...", end="\r")

    print(f"\n Tüm MIDI'ler okundu. Ham Token Sayısı: {len(all_tokens)}")

    # BPE Sıkıştırma Algoritmasını Çalıştır
    compressed_tokens, bpe_dict = train_bpe(all_tokens, NUM_MERGES, BASE_VOCAB)
    print(f"\n BPE Sıkıştırma Tamamlandı! Yeni Token Sayısı: {len(compressed_tokens)}")

    # Sözlüğü Kaydet
    with open(OUTPUT_BPE, "w", encoding="utf-8") as f:
        json.dump(bpe_dict, f)

    # Veriyi Kaydet
    bin_data = np.array(compressed_tokens, dtype=np.uint16)
    bin_data.tofile(OUTPUT_BIN)

    print(f" Dosyalar kaydedildi: {OUTPUT_BIN} ve {OUTPUT_BPE}")


if __name__ == "__main__":
    os.makedirs("backend/checkpoints", exist_ok=True)
    run_preprocessing()