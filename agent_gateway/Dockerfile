# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM python:3.12-slim

WORKDIR /app

COPY ./requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ./src ./app

# The gateway faces the internet through a TLS proxy, so it does not run as root.
RUN useradd --system --uid 10001 gateway
USER gateway

EXPOSE 8020

# --factory: settings are read and checked when the app is built, so a missing
# or malformed PUBLIC_BASE_URL stops startup instead of serving a bad document.
CMD ["uvicorn", "--factory", "app.main:create_app", "--host", "0.0.0.0", "--port", "8020"]
