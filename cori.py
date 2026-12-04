"""
rooMusic - divide la traccia della voce in voce principale e cori (modello Mel-RoFormer Karaoke di aufr33 e viperx).

Gira nell'ambiente separato /opt/kar, lanciato da handler.py:
    /opt/kar/bin/python /cori.py richiesta.json risposta.json
richiesta: {"audio": "vocals.wav", "out": "cartella dove mettere lead.wav e backing.wav"}
risposta:  {"ok": true, "lead": "...", "backing": "..." oppure null se i cori non ci sono}

Il modello si cerca prima nella cartella Hugging Face di Pure Voltage (sottocartella «karaoke»),
altrimenti si scarica dall'originale (circa 900 MB, una volta per worker acceso).
Qualsiasi errore fa uscire con codice diverso da 0: handler.py lascia la voce com'era.
"""
import os
# l'immagine di RunPod ha numpy con Intel MKL, l'ambiente dei cori usa librerie con GNU OpenMP:
# senza queste due righe si bloccano a vicenda («MKL_THREADING_LAYER=INTEL is incompatible with libgomp»)
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
os.environ.setdefault("MKL_SERVICE_FORCE_INTEL", "1")
import glob
import json
import os
import shutil
import subprocess
import sys
import time

REPO = os.environ.get("PV_MODELS", "Purevoltage/pure-voltage-models")
SUB = "karaoke"
SRC = "jarredou/aufr33-viperx-karaoke-melroformer-model"
CKPT, CONF = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt", "config_mel_band_roformer_karaoke.yaml"
LOCAL = "/tmp/pvmodels"


def say(msg):
    print("@@ " + msg, flush=True)


def assets():
    root = "/runpod-volume/huggingface-cache/hub/models--" + REPO.replace("/", "--") + "/snapshots"
    for d in ["/models/pv"] + sorted(glob.glob(root + "/*"), key=os.path.getmtime, reverse=True) + [LOCAL]:
        ck, cf = os.path.join(d, SUB, CKPT), os.path.join(d, SUB, CONF)
        if os.path.exists(ck) and os.path.exists(cf):
            return ck, cf
    say("Prima volta su questo worker: scarico il modello dei cori (circa un minuto)")
    dst = os.path.join(LOCAL, SUB)
    os.makedirs(dst, exist_ok=True)
    return scarica(CKPT, dst), scarica(CONF, dst)


GH = "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/"
# dove prendere ogni file: prima GitHub (nessuna chiave, mai «non autorizzato»), poi Hugging Face
FONTI = {
    CKPT: [GH + CKPT, "https://huggingface.co/%s/resolve/main/%s" % (SRC, CKPT)],
    CONF: [GH + "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml",
           "https://huggingface.co/%s/resolve/main/%s" % (SRC, CONF)],
}
# impronta del modello originale (dalla pagina di Hugging Face): se un file scaricato è diverso, non lo uso
SHA = {CKPT: "1de20d459332fe8869aeb01327a31df0032262706e1365114e852dc271779813"}


def scarica(nome, dst):
    """scarica un file del modello senza chiavi; controlla l'impronta del modello"""
    import hashlib
    import urllib.request
    fin = os.path.join(dst, nome)
    if os.path.exists(fin) and os.path.getsize(fin) > 0:
        return fin
    errori = []
    for url in FONTI[nome]:
        tmp = fin + ".part"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rooMusic-worker"})
            h = hashlib.sha256()
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    h.update(b)
            if nome in SHA and h.hexdigest() != SHA[nome]:
                raise RuntimeError("file diverso dall'originale")
            os.replace(tmp, fin)
            return fin
        except Exception as e:
            errori.append("%s: %s" % (url.split("/")[2], str(e)[:120]))
            try:
                os.remove(tmp)
            except OSError:
                pass
    raise RuntimeError("modello dei cori non scaricato (" + "; ".join(errori) + ")")


def target_name(cf):
    """che cosa produce il modello: la base con i cori («karaoke») o la voce principale"""
    try:
        import yaml
        c = yaml.safe_load(open(cf)) or {}
        t = c.get("training") or {}
        return str(t.get("target_instrument") or (t.get("instruments") or [""])[0] or "").lower()
    except Exception:
        return "karaoke"


def active_seconds(x, sr):
    import numpy as np
    m = x.mean(axis=1) if x.ndim > 1 else x
    k = len(m) // sr
    if k < 1:
        return 0
    r = np.sqrt(np.mean(m[:k * sr].reshape(k, sr) ** 2, axis=1))
    return int((r > 0.01).sum())


def main(req_path, out_path):
    t0 = time.time()
    req = json.load(open(req_path))
    import numpy as np
    import soundfile as sf
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("serve la scheda video")
    ck, cf = assets()
    work = req["out"] + "_cori"
    inp, sto = os.path.join(work, "in"), os.path.join(work, "out")
    os.makedirs(inp, exist_ok=True)
    os.makedirs(sto, exist_ok=True)
    os.makedirs(req["out"], exist_ok=True)
    wav = os.path.join(inp, "voce.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", req["audio"], "-ac", "2", "-ar", "44100", wav],
                   check=True, timeout=300)
    say("Divido la voce principale dai cori")
    exe = os.path.join(os.path.dirname(sys.executable), "melband-roformer-infer")
    env = dict(os.environ, MKL_THREADING_LAYER="GNU", MKL_SERVICE_FORCE_INTEL="1")
    pr = subprocess.run([exe, "--config_path", cf, "--model_path", ck, "--input_folder", inp, "--store_dir", sto],
                        capture_output=True, text=True, timeout=1500, env=env)
    print(pr.stdout[-3000:], pr.stderr[-3000:], flush=True)
    if pr.returncode != 0:
        raise RuntimeError("melband-roformer-infer: " + (pr.stderr or pr.stdout)[-800:])
    outs = glob.glob(os.path.join(sto, "**", "*.wav"), recursive=True)
    if not outs:
        raise RuntimeError("il modello dei cori non ha prodotto file")
    tgt = target_name(cf)
    suf = {os.path.splitext(os.path.basename(w))[0].lower().rsplit("_", 1)[-1]: w for w in outs}
    # il file del modello è quello che porta il nome del suo bersaglio; l'altro lo calcolo io (voce meno bersaglio)
    tfile = suf.get(tgt) or suf.get("vocals") or outs[0]
    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    t, _ = sf.read(tfile, dtype="float32", always_2d=True)
    n = min(len(x), len(t))
    if t.shape[1] < x.shape[1]:
        t = np.repeat(t[:, :1], x.shape[1], axis=1)
    x, t = x[:n], t[:n, :x.shape[1]]
    rest = x - t
    # il modello «karaoke» tiene la base con i cori: passandogli solo la voce, il suo risultato sono i cori
    if any(w in tgt for w in ("karaoke", "instrum", "other", "back")):
        lead, back = rest, t
    else:
        lead, back = t, rest
    # prova vera su RunPod (4/12, «Nel cuore della notte»): con questo modello e queste impostazioni le due parti
    # uscivano scambiate (voce principale nei cori e viceversa), quindi le inverto
    lead, back = back, lead
    # controllo: la voce principale è quasi sempre la parte più forte; se è il contrario le ho scambiate
    rl, rb = float(np.sqrt(np.mean(lead ** 2))), float(np.sqrt(np.mean(back ** 2)))
    if rl < rb * 0.35:
        lead, back = back, lead
    lp, bp = os.path.join(req["out"], "lead.wav"), os.path.join(req["out"], "backing.wav")
    sf.write(lp, lead, sr)
    has = active_seconds(back, sr) >= 4
    if has:
        sf.write(bp, back, sr)
    shutil.rmtree(work, ignore_errors=True)
    json.dump({"ok": True, "lead": lp, "backing": bp if has else None, "target": tgt,
               "seconds": round(time.time() - t0, 1)}, open(out_path, "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
