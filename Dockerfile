# Serving image for the insurance model.
# The model is BAKED in: the pipeline trains it first, then this build
# copies model/model.pkl into the image. No training happens in here.
FROM python:3.12-slim

WORKDIR /opt/insurance

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app/ ./
COPY model/ ./model/

# The git commit is passed in at build time so /health shows which version is live
ARG MODEL_VERSION=local
ENV MODEL_VERSION=${MODEL_VERSION}

EXPOSE 5000
CMD ["python", "app.py"]
