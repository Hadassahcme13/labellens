FROM python:3.11-slim

# OpenCV system libraries + git (the CLIP tokenizer is installed from GitHub)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch keeps the image smaller; the app only runs inference
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Bake the pretrained weights into the image so the app works offline:
#   YOLOE (open-vocabulary detector) + its MobileCLIP text encoder,
#   prompt-free YOLOE ("find all objects") and MobileSAM.
WORKDIR /opt/weights
RUN python -c "from ultralytics import YOLOE, SAM; m = YOLOE('yoloe-11s-seg.pt'); \
m.set_classes(['object'], m.model.get_text_pe(['object'])); YOLOE('yoloe-11s-seg-pf.pt'); SAM('mobile_sam.pt')" && ls -la /opt/weights

COPY backend /app/backend
ENV DATA_DIR=/app/data MODELS_DIR=/app/models \
    OPEN_VOCAB_WEIGHTS=/opt/weights/yoloe-11s-seg.pt DISCOVER_WEIGHTS=/opt/weights/yoloe-11s-seg-pf.pt \
    SAM_WEIGHTS=/opt/weights/mobile_sam.pt
EXPOSE 8000
# run from /opt/weights so the text-encoder file is found there
CMD ["uvicorn", "app.main:app", "--app-dir", "/app/backend", "--host", "0.0.0.0", "--port", "8000"]
