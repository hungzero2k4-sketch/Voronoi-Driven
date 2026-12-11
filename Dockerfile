FROM python:3.12-slim-bookworm

ENV PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 space

COPY ["Giao Diện dự đoán/Huung/requirements.txt", "/tmp/requirements.txt"]
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 \
    && python -m pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /home/space/app
COPY --chown=1000:1000 ["Giao Diện dự đoán/Huung/Web", "/home/space/app/Web"]
COPY --chown=1000:1000 ["Giao Diện dự đoán/Huung/ML", "/home/space/app/ML"]
COPY --chown=1000:1000 ["Giao Diện dự đoán/Huung/CS_Orthogrid_Buckle.inp", "/home/space/app/CS_Orthogrid_Buckle.inp"]

USER space
WORKDIR /home/space/app/Web/backend
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
