FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
ARG PIP_INDEX_URL
RUN pip install --no-cache-dir -r requirements.txt
COPY retrieval.py bot.py server.py form.html ./
COPY index/store.zip index/
CMD ["python", "server.py"]
