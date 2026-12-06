FROM python:3.12

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates

ADD https://astral.sh/uv/install.sh /install.sh

RUN chmod -R 655 /install.sh && /install.sh && rm /install.sh

COPY ./uv.lock ./pyproject.toml ./

ENV PATH="/root/.local/bin/:$PATH"

RUN uv sync --locked

ADD ./app /app

WORKDIR /app

# Worker count comes from WEB_CONCURRENCY (uvicorn reads it; app_state.py also uses
# it to split CPU threads between workers). Override at `docker run` / in compose.
ENV WEB_CONCURRENCY=2

ENTRYPOINT ["uv", "run", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--limit-concurrency", "256"]