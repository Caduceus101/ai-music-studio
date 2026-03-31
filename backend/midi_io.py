from __future__ import annotations
import numpy as np
import pretty_midi
from typing import List

class MidiCodec:
    def __init__(self):
        # MULTI-TRACK VOCABULARY (518 Kelime)
        self.START_NOTE_ON = 0  # 0 - 127
        self.START_NOTE_OFF = 128  # 128 - 255
        self.START_TIME = 256  # 256 - 355
        self.START_VEL = 356  # 356 - 387
        self.START_PROGRAM = 388  # 388 - 515 (128 Farklı Enstrüman)
        self.DRUM_TRACK = 516  # 516 ( Davul Kanalı Belirteci)
        self.EOS_ID = 517  # 517 (Şarkı Sonu)
        self.vocab_size = 518
        self.time_step = 0.01  # 10ms
        self.vel_bins = np.linspace(0, 127, 32, dtype=int)
    #  EĞİTİM İÇİN (MIDI'Yİ SÖZLÜĞE ÇEVİR)
    def midi_to_tokens(self, mid_path: str) -> List[int]:
        try:
            pm = pretty_midi.PrettyMIDI(str(mid_path))
        except:
            return []
        events = []
        for inst in pm.instruments:
            # Enstrüman kimliğini belirle
            inst_id = self.DRUM_TRACK if inst.is_drum else self.START_PROGRAM + inst.program
            for note in inst.notes:
                # Her nota için HANGİ enstrümana ait olduğunu da kaydediyoruz
                events.append(
                    {'time': note.start, 'type': 'on', 'pitch': note.pitch, 'vel': note.velocity, 'inst': inst_id})
                events.append({'time': note.end, 'type': 'off', 'pitch': note.pitch, 'vel': 0, 'inst': inst_id})
        # Zaman akışına göre kronolojik olarak sırala
        events.sort(key=lambda x: x['time'])
        tokens = []
        current_time = 0.0
        current_vel_bin = -1
        current_inst = -1  # O an aktif olan enstrüman
        for e in events:
            #  Zaman Kayması (Zamanı İlerlet)
            delta = e['time'] - current_time
            if delta < 0.01: delta = 0
            while delta >= self.time_step:
                steps = min(int(delta / self.time_step), 100)
                if steps > 0:
                    tokens.append(self.START_TIME + (steps - 1))
                    delta -= steps * self.time_step
                    current_time += steps * self.time_step

            # Enstrüman Değişimi (Farklı bir kanala geçiliyorsa haber ver)
            if e['inst'] != current_inst:
                tokens.append(e['inst'])
                current_inst = e['inst']
            # Şiddet (Velocity)
            if e['type'] == 'on':
                vel_bin = np.abs(self.vel_bins - e['vel']).argmin()
                if vel_bin != current_vel_bin:
                    tokens.append(self.START_VEL + vel_bin)
                    current_vel_bin = vel_bin
                tokens.append(self.START_NOTE_ON + e['pitch'])
            else:
                tokens.append(self.START_NOTE_OFF + e['pitch'])

        tokens.append(self.EOS_ID)
        return tokens
    # ÜRETİM İÇİN (SÖZLÜĞÜ ÇOK KANALLI MIDI'YE ÇEVİR)
    def tokens_to_pretty_midi(self, tokens: List[int], genre: str = "AI", tempo: int = 120) -> pretty_midi.PrettyMIDI:
        pm = pretty_midi.PrettyMIDI(initial_tempo=float(tempo))
        instruments_dict = {}  # Sahnede yaratılan enstrümanları hafızada tutar
        current_time = 0.0
        current_vel = 80
        active_notes = {}  # { (pitch, inst_id): start_time }
        current_inst_id = self.START_PROGRAM  # Varsayılan: Grand Piano
        for t in tokens:
            # Zaman
            if self.START_TIME <= t < (self.START_TIME + 100):
                steps = (t - self.START_TIME) + 1
                current_time += steps * self.time_step

            # Şiddet
            elif self.START_VEL <= t < (self.START_VEL + 32):
                idx = t - self.START_VEL
                current_vel = self.vel_bins[idx]

            # Enstrüman / Kanal Seçimi
            elif self.START_PROGRAM <= t < self.DRUM_TRACK:
                current_inst_id = t
                if current_inst_id not in instruments_dict:
                    prog_num = t - self.START_PROGRAM
                    instruments_dict[current_inst_id] = pretty_midi.Instrument(program=prog_num,
                                                                               name=f"Inst {prog_num}")
                    pm.instruments.append(instruments_dict[current_inst_id])

            elif t == self.DRUM_TRACK:
                current_inst_id = t
                if current_inst_id not in instruments_dict:
                    instruments_dict[current_inst_id] = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
                    pm.instruments.append(instruments_dict[current_inst_id])

            # Nota Bas (Aktif olan enstrümana yaz)
            elif self.START_NOTE_ON <= t < (self.START_NOTE_ON + 128):
                p = t - self.START_NOTE_ON
                if current_inst_id in instruments_dict:  # Enstrüman yaratılmışsa
                    active_notes[(p, current_inst_id)] = (current_time, current_vel)

            # Nota Bırak
            elif self.START_NOTE_OFF <= t < (self.START_NOTE_OFF + 128):
                p = t - self.START_NOTE_OFF
                key = (p, current_inst_id)
                if key in active_notes:
                    start_t, vel = active_notes.pop(key)
                    dur = max(0.05, current_time - start_t)  # Minimum 50ms basılı tut

                    note = pretty_midi.Note(velocity=vel, pitch=p, start=start_t, end=start_t + dur)
                    instruments_dict[current_inst_id].notes.append(note)

        return pm

    def tokens_to_midi(self, tokens: List[int], output_path: str, genre: str = "AI", tempo: int = 120):
        pm = self.tokens_to_pretty_midi(tokens, genre=genre, tempo=tempo)
        pm.write(str(output_path))
        print(f" Multi-Track MIDI Kaydedildi: {output_path}")