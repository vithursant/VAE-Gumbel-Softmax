## Dockerfile to build VAE-Gumbel-Softmax container image (CPU training)

FROM python:3.13-slim
LABEL maintainer="Vithursan Thangarasa"

WORKDIR /root/vae_gumbel_softmax

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ./ /root/vae_gumbel_softmax

CMD ["python", "vae_gumbel_softmax.py"]
