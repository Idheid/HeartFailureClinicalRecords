# Heart Failure Risk Predictor - Hugging Face Spaces (Docker SDK)
FROM python:3.12-slim

WORKDIR /app

# Dependencies dulu (cache layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Salin seluruh aplikasi
COPY . .

# HF Spaces mengharapkan app pada port 7860
ENV PORT=7860
EXPOSE 7860

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "2", "--timeout", "120", "app:app"]
