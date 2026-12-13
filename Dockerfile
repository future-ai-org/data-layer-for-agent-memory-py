FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml ./
COPY agentic_data_layer ./agentic_data_layer
RUN pip install --no-cache-dir .

ENV ADL_DATA_DIR=/data
VOLUME /data
EXPOSE 8080 8765

# Dashboard by default; the compose file also runs the MCP server from this image.
CMD ["adl-dashboard", "--host", "0.0.0.0", "--port", "8080"]
