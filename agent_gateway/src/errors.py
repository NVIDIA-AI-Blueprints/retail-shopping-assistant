# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Poppy error responses: a JSON body with an `error` code (spec 7 and 8.13)."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import trace


class PoppyError(Exception):
    def __init__(self, status: int, error: str, description: str | None = None, **fields: str):
        super().__init__(error)
        self.status = status
        self.error = error
        self.description = description
        self.fields = fields


def install_error_handler(app: FastAPI) -> None:
    @app.exception_handler(PoppyError)
    async def _poppy_error(request: Request, exc: PoppyError) -> JSONResponse:
        trace.note(request, outcome=exc.error)
        body = {"error": exc.error, **exc.fields}
        if exc.description:
            body["error_description"] = exc.description
        return JSONResponse(body, status_code=exc.status)
