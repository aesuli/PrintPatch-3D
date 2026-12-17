# The Debian release is named so osmium-tool does not change under a rebuild.
FROM python:3.11-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# osmium-tool filters region extracts far faster than pyosmium can.
RUN apt-get update && \
    apt-get install -y --no-install-recommends osmium-tool && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static

# uid 999: compose.yml hands the data folders to it.
RUN groupadd --system --gid 999 printpatch && \
    useradd --system --uid 999 --gid printpatch --home-dir /app printpatch && \
    mkdir -p /app/data && \
    chown -R printpatch:printpatch /app/data

USER printpatch

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
