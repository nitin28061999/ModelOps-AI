FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir mlflow==3.17.2 psycopg[binary]==3.2.3
WORKDIR /mlflow
EXPOSE 5000
