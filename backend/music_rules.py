# backend/music_rules.py
import numpy as np

"""
MÜZİKAL BİLGİ TABANI (Arachno SoundFont / General MIDI Uyumlu)
Notlar: 0=C (Do), 1=C#, 2=D, 3=D#, 4=E, 5=F, 6=F#, 7=G, 8=G#, 9=A, 10=A#, 11=B
"""

GENRE_RULES = {
    "Rock": {
        "allowed_pitch_classes": [0, 2, 4, 7, 9],
        "tempo_range": [110, 140],

        "instruments": {
            "lead": {
                "program": 27,  # Clean Electric Guitar (Akorları çamurlaştırmadan, net ve rock tınısıyla verir)
                "midi_range": [30, 85],
                "velocity_range": [70, 110]
            },
            "bass": {
                "program": 34,  # Picked Bass (Standart rock bası, tok vurur, komik duyulmaz)
                "midi_range": [24, 48],
                "velocity_range": [90, 120]
            }
        },
        "drum_kit": 0
    },

    "Electronic": {
        # C Minor Aeolian (Karanlık, kulüp tarzı EDM)
        # Sadece Do, Re, Re#, Fa, Sol, Sol#, La#
        "allowed_pitch_classes": [0, 2, 3, 5, 7, 8, 10],
        "tempo_range": [120, 138],

        "instruments": {
            "lead": {
                "program": 81,  # Sawtooth Wave (Süper elektronik ses)
                "midi_range": [48, 84],
                "velocity_range": [70, 100]
            },
            "bass": {
                "program": 38,  # Synth Bass 1
                "midi_range": [24, 40],
                "velocity_range": [100, 127]  # Elektronik baslar sert vurmalı
            }
        },
        "drum_kit": 25  # TR-808 Dance Kit (Arachno'daki EDM davulu)
    },

    "Pop": {
        # C Major (Mutlu, evrensel, beyaz tuşlar)
        "allowed_pitch_classes": [0, 2, 4, 5, 7, 9, 11],
        "tempo_range": [95, 120],

        "instruments": {
            "lead": {
                "program": 0,  # Acoustic Grand Piano
                "midi_range": [40, 80],
                "velocity_range": [60, 100]  # Daha yumuşak ve dinamik çalım
            },
            "bass": {
                "program": 34,  # Picked Bass
                "midi_range": [28, 48],
                "velocity_range": [80, 110]
            }
        },
        "drum_kit": 0
    }
}


def get_allowed_midi_notes(genre: str):
    """
    Transformer'ın 0-127 arası piyanodaki tüm tuşlara basmasını engeller.
    Sadece seçilen türün gamına ait olan "güvenli" notaların listesini verir.
    """
    if genre not in GENRE_RULES:
        genre = "Pop"  # Hata olursa Pop gamına dön

    allowed_classes = GENRE_RULES[genre]["allowed_pitch_classes"]

    safe_notes = []
    for note in range(128):
        if (note % 12) in allowed_classes:
            safe_notes.append(note)

    return safe_notes