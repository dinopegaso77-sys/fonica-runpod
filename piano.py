"""Note del piano con Basic Pitch (Spotify, licenza Apache-2.0).
Si avvia nell'ambiente separato /opt/bp, così le sue librerie non cambiano quelle del worker.
uso: /opt/bp/bin/python /piano.py ingresso.wav uscita.json"""
import sys, json

def main():
    src, out = sys.argv[1], sys.argv[2]
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH
    _, _, events = predict(src, ICASSP_2022_MODEL_PATH, onset_threshold=0.5, frame_threshold=0.3,
                           minimum_note_length=80, minimum_frequency=27.5, maximum_frequency=4200,
                           multiple_pitch_bends=False, melodia_trick=True)
    notes = []
    for ev in events:
        s, e, p, a = float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3])
        if e - s >= 0.05 and 21 <= p <= 108:
            notes.append([round(s, 3), round(e, 3), p, round(a, 2)])
    notes.sort(key=lambda n: (n[0], n[2]))
    with open(out, "w") as f:
        json.dump({"notes": notes}, f)

if __name__ == "__main__":
    main()
