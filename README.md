#  AI Music Studio: Local Multi-Track MIDI & Audio Generation

**AI Music Studio**, PyTorch ve Apple Metal Performance Shaders (MPS) kullanılarak sıfırdan geliştirilmiş, tamamen yerel (local) çalışan otonom bir yapay zeka müzik stüdyosudur. Sistem, müziği tek bir piyano kanalı olarak değil; bas, davul ve melodilerin farklı kanallarda senkronize aktığı bir **orkestra** olarak besteler ve SoundFont (SF2) motoruyla stüdyo kalitesinde sese (.wav) dönüştürür.

##  Öne Çıkan Özellikler

* **Optimizasyonu:** Eğitim ve üretim süreçleri, bulut sunuculara ihtiyaç duymadan Apple Silicon mimarisinde çalışır. 16 GB birleşik bellek kapasitesi, SSD swap darboğazına düşmemek için **1024 Context Length** ile sınırlandırılarak mükemmel performans/kalite dengesi sağlanmıştır.
* **Otonom Orkestrasyon (Seeding):** Model, kısıtlayıcı gam kurallarına hapsedilmez. Kullanıcının seçtiği müzik türüne göre sadece başlangıç enstrümanlarını (Tohum) alır ve geri kalan davul ataklarını, akor geçişlerini otonom olarak besteler.
* **Gerçek Zamanlı SF2 Render:** Üretilen çok kanallı MIDI veri seti, FluidSynth ve `studio.sf2` ses bankası ile anında gerçek enstrüman seslerine dönüştürülür.

## Sistem Mimarisi (4 Aşamalı Pipeline)

1. **BPE Sözlüğü (`preprocess.py`):** Müzikal matrisleri sıkıştırmak için NLP tabanlı Byte Pair Encoding kullanır. 518 temel kelimenin (Enstrümanlar, Zaman, Şiddet) üzerine, yerel RAM'i yormayacak şekilde en sık kullanılan **200 yeni ritim/akor kelimesi** eklenerek (`bpe_merges.json`) modelin hafızası optimize edilir.
2. **Multi-Track MIDI Codec (`midi_io.py`):** Yapay zekadan çıkan tek boyutlu diziyi analiz eder. Davul kitlerini (Kanal 10) ve diğer enstrümanları izole MIDI kanallarına ayırarak seslerin çamurlaşmasını engeller.
3. **FlashAttention Transformer (`transformer_model.py`):** Apple MPS çekirdekleri için optimize edilmiş, bellek şişmelerini SDPA ile engelleyen ~115 milyon parametreli otoregresif dil modelidir.
4. **DSP & Mix Mastering (`server.py` & `mix_master.py`):** FluidSynth, MIDI kanallarını otomatik okuyarak SF2 dosyasındaki doğru sample'ları giydirir. Çıkan ham ses; *DC Block*, *Soft Clipping* (Analog Drive) ve *True Peak Normalization* (-1.0 dBFS) filtrelerinden geçirilerek stüdyo standartlarına getirilir.

##  Kurulum Gereksinimleri

* **İşletim Sistemi / Donanım:** macOS (Apple Silicon M-Serisi önerilir). Minimum 16 GB RAM.
* **Yazılım:** Python 3.12+
* **Harici Bağımlılık:** `fluidsynth` (macOS için: `brew install fluidsynth`)
* **Gerekli Dosyalar:** * Veri seti için `model_dataset/midi/` klasörüne MIDI dosyaları eklenmelidir.
  * Kök dizinde (veya backend içinde) `studio.sf2` dosyası bulunmalıdır.

**Sanal Ortam Kurulumu:**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
