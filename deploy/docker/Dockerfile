FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml .
COPY src ./src

RUN uv pip install --system --no-cache .

# For the job that brings the database up to date before Prism starts.
COPY alembic.ini .
COPY alembic ./alembic

# By number, because Kubernetes can't tell from a name that it isn't root.
RUN useradd --system --uid 10001 --create-home prism
USER 10001

EXPOSE 8000

CMD ["uvicorn", "prism.main:app", "--host", "0.0.0.0", "--port", "8000"]
