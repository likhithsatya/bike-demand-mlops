FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY demand demand
COPY data data
COPY docs/replay.json docs/
RUN useradd --create-home app && mkdir state && chown -R app /srv
USER app
EXPOSE 8000
HEALTHCHECK --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "demand.api:app", "--host", "0.0.0.0", "--port", "8000"]
