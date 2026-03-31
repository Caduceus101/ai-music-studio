# backend/self_learning.py
import sys, os, json, time, traceback, gc
from pathlib import Path
import torch
import torch.nn as nn
from .midi_io import MidiCodec
from .transformer_model import MusicTransformer
from .dataset import make_loader_bin  # Hatalı make_loader silindi!


class WebLogger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log_path = filename

    def write(self, message):
        self.terminal.write(message)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(message)

    def flush(self): pass


def run(dataset_dir: str, epochs: int, batch_size: int, device: str):
    ckpt_dir = Path("backend/checkpoints")
    ckpt_path = ckpt_dir / "mt.ckpt"
    log_path = ckpt_dir / "terminal.log"
    stop_path = ckpt_dir / "STOP.txt"

    # Log dosyasını sıfırla ve yönlendir
    if log_path.exists(): log_path.unlink()
    sys.stdout = WebLogger(log_path)

    try:
        # BPE Sözlük Boyutu Tespiti
        base_vocab = 518
        vocab_size = base_vocab
        bpe_path = ckpt_dir / "bpe_merges.json"
        if bpe_path.exists():
            with open(bpe_path, "r") as f:
                vocab_size = base_vocab + len(json.load(f))

        model = MusicTransformer(vocab_size=vocab_size, device=device)

        step = 0
        if ckpt_path.exists():
            sd = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(sd.get("model", sd), strict=False)
            step = sd.get("step", 0)
            print(f"[*] Checkpoint yuklendi. Adim: {step}")

        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        loader = make_loader_bin(str(ckpt_dir / "dataset.bin"), batch_size, 1024)
        loss_fn = nn.CrossEntropyLoss()

        print(f"[!] Egitim Basladi. Cihaz: {device}")

        for ep in range(epochs):
            for i, (x, y) in enumerate(loader):
                #  GÜVENLİ DURDURMA
                if stop_path.exists():
                    print("\n[!] Durdurma sinyali alindi. Kaydediliyor...")
                    torch.save({"model": model.state_dict(), "step": step}, ckpt_path)
                    stop_path.unlink()
                    return

                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type="mps" if device == "mps" else "cpu"):
                    logits, _ = model(x)
                    loss = loss_fn(logits.view(-1, vocab_size), y.view(-1))

                loss.backward()
                opt.step()
                opt.zero_grad()


                # Kayıt işlemi için loss değerini silmeden önce güvenli bir değişkene kopyalıyoruz
                loss_val = loss.item()

                # İşimiz biten dev matrisleri bellekten zorla siliyoruz
                del x, y, logits, loss
                gc.collect()  # Python'un çöp toplayıcısını zorla çalıştır

                if device == "mps":
                    torch.mps.empty_cache()  # Şimdi MPS belleği gerçekten boşaltabilir
                # ------------------------------------------

                # UI Güncelleme (Her 5 adımda bir)
                if i % 5 == 0:
                    with open(ckpt_dir / "progress.json", "w") as f:
                        json.dump({"pct": (i / len(loader)) * 100, "step": step, "loss": loss_val, "epoch": ep + 1},
                                  f)

                #  150 ADIMDA BİR OTO-KAYIT
                if step % 150 == 0:
                    torch.save({"model": model.state_dict(), "step": step}, ckpt_path)
                    print(f"[*] Oto-kayit yapildi (Adim {step})")

                step += 1

    except Exception as e:
        print(f"\n[X] HATA: {str(e)}")
    finally:
        sys.stdout = sys.stdout.terminal  # Çıkışta terminale geri dön