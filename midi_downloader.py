# midi_downloader.py
import os
import urllib.request
import zipfile

# Hedef klasörün
TARGET_DIR = "model_dataset/midi"
DATASET_URL = "https://github.com/music-x-lab/POP909-Dataset/archive/refs/heads/master.zip"


def download_and_extract(url, extract_to):
    os.makedirs(extract_to, exist_ok=True)
    zip_path = os.path.join(extract_to, "pop909_orijinal.zip")

    print(f" İndiriliyor: {url}")
    print(" Lütfen bekleyin, GitHub'dan orijinal Pop909 arşivi indiriliyor...")

    try:
        urllib.request.urlretrieve(url, zip_path)
        print(" İndirme tamamlandı! Şimdi dosyalar çıkartılıyor...")

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)

        os.remove(zip_path)  # Zip'i sil

        # --- ELEKTRİK SÜPÜRGESİ (Gereksiz dosyaları sil) ---
        print(" Gereksiz GitHub dosyaları (README, .py, .ipynb) temizleniyor...")
        deleted_count = 0
        repo_dir = os.path.join(extract_to, "POP909-Dataset-master")

        if os.path.exists(repo_dir):
            for root, dirs, files in os.walk(repo_dir):
                for file in files:
                    # Sadece MIDI olmayanları sil
                    if not file.lower().endswith(('.mid', '.midi')):
                        os.remove(os.path.join(root, file))
                        deleted_count += 1

        print(f" Temizlik bitti! {deleted_count} adet gereksiz dosya çöpe atıldı.")
        print(f" Geriye sadece saf MIDI dosyaları kaldı!")

    except Exception as e:
        print(f" Bir hata oluştu: {e}")


if __name__ == "__main__":
    download_and_extract(DATASET_URL, TARGET_DIR)