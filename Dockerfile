FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]"
ENV HANDREVIEW_DB=/data/handreview.db PORT=8000
VOLUME /data
EXPOSE 8000
CMD ["handreview-serve"]
