FROM python:3.12-slim

ARG USER_ID=1000
ARG USER_NAME=app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    POETRY_VERSION=1.8.3 \
    POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_CREATE=false \
    POETRY_HOME=/opt/poetry \
    PATH="/opt/poetry/bin:${PATH}"

RUN apt-get -qq update \
    && apt-get -qq -y install --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

RUN curl -sSL https://install.python-poetry.org | python3 - --version ${POETRY_VERSION}

RUN useradd --create-home --uid ${USER_ID} --shell /bin/bash ${USER_NAME}

WORKDIR /app
COPY pyproject.toml /app/
RUN poetry install --no-root --no-ansi

COPY e-commerce /app/e-commerce
COPY docker/scripts/start-streamlit-app.sh /usr/local/bin/start-streamlit-app
RUN chmod +x /usr/local/bin/start-streamlit-app \
    && chown -R ${USER_NAME}:${USER_NAME} /app

USER ${USER_NAME}
WORKDIR /app/e-commerce

EXPOSE 8080
CMD ["start-streamlit-app"]
