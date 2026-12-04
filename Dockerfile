# Pure Voltage - Demucs + Whisper su RunPod Serverless (scheda video NVIDIA)
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# versioni bloccate per tutte le installazioni: una ricostruzione futura non può prendere librerie che non vanno d'accordo
COPY vincoli.txt /vincoli.txt
ENV PIP_CONSTRAINT=/vincoli.txt
# ffmpeg per l'audio, compilatore per i pacchetti che non arrivano già pronti
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip wheel Cython "setuptools<70"
# torchaudio della stessa versione di torch, così non viene sostituito
RUN pip install "torchaudio==2.3.1" --index-url https://download.pytorch.org/whl/cu121
RUN pip install "demucs==4.0.1"
# whisper si costruisce con il setuptools già installato (le versioni nuove non lo compilano)
RUN pip install --no-build-isolation "openai-whisper==20240930"
RUN pip install "runpod>=1.6" soundfile
# riconoscimento delle voci per i duetti (SpeechBrain ECAPA)
RUN pip install "speechbrain==1.0.3" "huggingface_hub>=0.20,<0.27"

# testi delle canzoni con Qwen3-ASR: ambiente separato /opt/qwen che usa torch del sistema ma ha le sue librerie
# (transformers e huggingface_hub più nuovi), così Demucs, Whisper e SpeechBrain non cambiano.
# I modelli NON sono nell'immagine: arrivano dalla cartella Hugging Face di Pure Voltage (cache di RunPod o download).
COPY vincoli-qwen.txt /vincoli-qwen.txt
RUN apt-get update && apt-get install -y --no-install-recommends sox && rm -rf /var/lib/apt/lists/*
RUN python -m venv --system-site-packages /opt/qwen \
    && PIP_CONSTRAINT=/vincoli-qwen.txt /opt/qwen/bin/pip install --no-cache-dir "qwen-asr==0.0.6" hf_xet
# separatore nuovo BS-RoFormer SW (6 tracce) nello stesso ambiente. Se non si installa, la costruzione continua:
# il worker userà Demucs come sempre (lo dice il controllo finale qui sotto)
RUN PIP_CONSTRAINT=/vincoli-qwen.txt /opt/qwen/bin/pip install --no-cache-dir "bs-roformer-infer==0.1.5" \
    || echo "ATTENZIONE: separatore nuovo non installato, resta Demucs"

# voce principale e cori divisi: Mel-RoFormer Karaoke in un ambiente separato /opt/kar (usa torch del sistema),
# così il separatore delle 6 tracce e Qwen3 non cambiano. Se non si installa, la costruzione continua (i cori restano nella voce).
COPY vincoli-kar.txt /vincoli-kar.txt
RUN python -m venv --system-site-packages /opt/kar \
    && (PIP_CONSTRAINT=/vincoli-kar.txt /opt/kar/bin/pip install --no-cache-dir "melband-roformer-infer==0.1.5" "huggingface_hub>=0.34,<1.0" hf_xet pyyaml \
        && /opt/kar/bin/melband-roformer-infer --help > /dev/null && echo "modello dei cori ok" \
        || (rm -rf /opt/kar && echo "ATTENZIONE: modello dei cori non installato, i cori restano dentro la voce"))

# note del piano (tablatura del piano): Basic Pitch di Spotify (Apache-2.0) in un ambiente separato /opt/bp,
# così le sue librerie non cambiano quelle del worker. Se non si installa, la costruzione continua (il resto funziona).
RUN python -m venv /opt/bp \
    && (PIP_CONSTRAINT= /opt/bp/bin/pip install --no-cache-dir "basic-pitch==0.4.0" "onnxruntime==1.19.2" "numpy<2" \
        && /opt/bp/bin/python -c "from basic_pitch import ICASSP_2022_MODEL_PATH; from basic_pitch.inference import Model; Model(ICASSP_2022_MODEL_PATH); print('basic pitch ok', ICASSP_2022_MODEL_PATH)" \
        || echo "ATTENZIONE: Basic Pitch non installato, la tablatura del piano resta quella fatta nell'app")

# scarica i modelli dentro l'immagine, così ogni avvio è più rapido
RUN python -c "from demucs.pretrained import get_model; [get_model(n) for n in ('htdemucs','htdemucs_6s','htdemucs_ft')]"
RUN python -c "import whisper; whisper.load_model('turbo', device='cpu')"
RUN python -c "from speechbrain.inference.speaker import EncoderClassifier; EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb', savedir='/models/ecapa')"

# video finale: sfondo e trucco con MediaPipe (stessi modelli dell'app), disegno con OpenCV e Pillow
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
# mediapipe 0.10.14 è stato tolto da PyPI (dicembre 2026): si prende la più vicina della stessa serie, che funziona ancora con numpy 1
RUN pip install "numpy<2" "mediapipe>=0.10.15,<0.10.22" "jax<0.4.31" "jaxlib<0.4.31" "opencv-contrib-python<4.11" "opencv-python-headless<4.11" pillow
RUN mkdir -p /models/mp /models/fonts \
    && curl -fsSL -o /models/mp/selfie_segmenter.tflite https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite \
    && curl -fsSL -o /models/mp/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
    && curl -fsSL -o /models/fonts/Inter.ttf "https://github.com/rsms/inter/raw/master/docs/font-files/InterVariable.ttf"
# i due modelli grandi stanno DENTRO l'immagine: così nessun worker deve scaricarli da Hugging Face all'avvio
# (da RunPod Hugging Face a volte risponde «non autorizzato» o va lentissimo). Se qui il download non riesce,
# la costruzione continua e il worker li cerca come prima.
RUN mkdir -p /models/pv/bs-roformer-sw /models/pv/karaoke \
    && (curl -fsSL --retry 3 -o /models/pv/bs-roformer-sw/BS-Rofo-SW-Fixed.ckpt https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt \
        && curl -fsSL --retry 3 -o /models/pv/bs-roformer-sw/BS-Rofo-SW-Fixed.yaml https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.yaml \
        && echo "separatore nell'immagine ok" \
        || (rm -rf /models/pv/bs-roformer-sw && echo "ATTENZIONE: separatore non incluso nell'immagine")) \
    && (curl -fsSL --retry 3 -o /models/pv/karaoke/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt \
        && echo "1de20d459332fe8869aeb01327a31df0032262706e1365114e852dc271779813  /models/pv/karaoke/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt" | sha256sum -c - \
        && curl -fsSL --retry 3 -o /models/pv/karaoke/config_mel_band_roformer_karaoke.yaml https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml \
        && echo "modello dei cori nell'immagine ok" \
        || (rm -rf /models/pv/karaoke && echo "ATTENZIONE: modello dei cori non incluso nell'immagine"))
RUN python -c "import mediapipe, cv2, PIL; from mediapipe.tasks.python import vision; print('video ok', mediapipe.__version__, cv2.__version__)"

COPY video.py /video.py
COPY tone.py /tone.py
COPY testi.py /testi.py
COPY copia.py /copia.py
COPY separa.py /separa.py
COPY cori.py /cori.py
COPY piano.py /piano.py
COPY handler.py /handler.py

# controllo finale: se una libreria non si carica, la costruzione si ferma qui e RunPod non riceve un worker guasto
RUN python -c "import numpy, scipy, torch, torchaudio, demucs, whisper, soundfile, runpod, speechbrain, cv2, mediapipe; print('controllo ok', 'numpy', numpy.__version__, 'torch', torch.__version__, 'runpod', runpod.__version__)" \
    && python -m demucs --help > /dev/null \
    && /opt/qwen/bin/python -c "import torch, transformers, huggingface_hub, qwen_asr; from qwen_asr import Qwen3ASRModel; print('qwen ok', 'torch', torch.__version__, 'transformers', transformers.__version__, 'hub', huggingface_hub.__version__)" \
    && python -c "import huggingface_hub, speechbrain; print('sistema ok', 'hub', huggingface_hub.__version__)" \
    && (/opt/qwen/bin/python -c "import bs_roformer; print('separatore nuovo ok')" && /opt/qwen/bin/bs-roformer-infer --help | head -40 || echo "separatore nuovo assente: si usa Demucs") \
    && cd / && python -c "import ast; [ast.parse(open(f).read()) for f in ('/handler.py', '/testi.py', '/copia.py', '/separa.py', '/piano.py', '/cori.py')]; import tone, video; print('worker ok')"
CMD ["python", "-u", "/handler.py"]
