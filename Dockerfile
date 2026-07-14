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

ENTRYPOINT ["uv", "run", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]