FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m nltk.downloader stopwords wordnet omw-1.4 vader_lexicon

COPY . /app

CMD ["uvicorn", "gsoc_backend.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
