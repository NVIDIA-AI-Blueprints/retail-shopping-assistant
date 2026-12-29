# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A minimal MCP server: Streamable HTTP with JSON responses, tools only.

Stateless: there is no `Mcp-Session-Id` and no server-initiated stream, so a
`GET` is `405` and any request may come first. Who a call shops for is decided
per HTTP request by the caller of `handle`, not by MCP.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, ValidationError

from . import trace

#: Newest first. `initialize` with any other version gets the newest.
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18")

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ToolError(Exception):
    """A failure the calling agent sees as a tool result, so it can act on it."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.body = {"error": code, "message": message, **({"details": details} if details else {})}


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    description: str
    params: type[Params]
    run: Callable[[Any, Any], Awaitable[dict[str, Any]]]
    read_only: bool = True
    destructive: bool = False

    def listing(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "inputSchema": self.params.model_json_schema(),
            "annotations": {
                "readOnlyHint": self.read_only,
                "destructiveHint": self.destructive,
                "openWorldHint": False,
            },
        }


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class McpServer:
    def __init__(
        self,
        name: str,
        version: str,
        instructions: str,
        tools: list[Tool],
        *,
        origin: str | None,
    ) -> None:
        self._info = {"name": name, "version": version}
        self._instructions = instructions
        self._tools = {tool.name: tool for tool in tools}
        self._origin = origin

    async def handle(self, request: Request, caller: Any) -> Response:
        origin = request.headers.get("origin")
        if origin is not None and origin != self._origin:
            # Agents call from servers; a browser page on another site may not (DNS rebinding).
            return Response(status_code=403)
        try:
            message = json.loads(await request.body())
        except ValueError:
            return _rpc_error(None, PARSE_ERROR, "body must be JSON", status=400)
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _rpc_error(
                None, INVALID_REQUEST, "expected one JSON-RPC 2.0 message", status=400
            )
        trace.note(request, action=message.get("method"))
        if "id" not in message or "method" not in message:
            # A notification or a response: accepted, nothing to answer.
            return Response(status_code=202)
        params = message.get("params") or {}
        try:
            if not isinstance(params, dict):
                raise _RpcError(INVALID_PARAMS, "params must be an object")
            if message["method"] == "tools/call":
                trace.note(
                    request,
                    tool=params.get("name"),
                    args=trace.arguments(params.get("arguments")),
                )
            result = await self._dispatch(message["method"], params, caller)
        except _RpcError as exc:
            trace.note(request, outcome=f"rpc_error_{exc.code}")
            return _rpc_error(message["id"], exc.code, str(exc))
        if result.get("isError"):
            trace.note(request, outcome=result["structuredContent"].get("error", "tool_error"))
        return JSONResponse({"jsonrpc": "2.0", "id": message["id"], "result": result})

    async def _dispatch(self, method: Any, params: dict[str, Any], caller: Any) -> dict:
        if method == "initialize":
            asked = params.get("protocolVersion")
            return {
                "protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                "capabilities": {"tools": {}},
                "serverInfo": self._info,
                "instructions": self._instructions,
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [tool.listing() for tool in self._tools.values()]}
        if method == "tools/call":
            return await self._call(params, caller)
        raise _RpcError(METHOD_NOT_FOUND, f"unknown method: {method}")

    async def _call(self, params: dict[str, Any], caller: Any) -> dict:
        tool = self._tools.get(params.get("name"))
        if tool is None:
            raise _RpcError(INVALID_PARAMS, f"unknown tool: {params.get('name')}")
        try:
            args = tool.params.model_validate(params.get("arguments") or {})
            return _result(await tool.run(args, caller))
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors()
            )
            return _result(ToolError("invalid_arguments", problems).body, is_error=True)
        except ToolError as exc:
            return _result(exc.body, is_error=True)


def _result(body: dict[str, Any], *, is_error: bool = False) -> dict:
    text = json.dumps(body, ensure_ascii=False)
    return {
        "content": [{"type": "text", "text": text}],
        "structuredContent": body,
        "isError": is_error,
    }


def _rpc_error(request_id: Any, code: int, message: str, status: int = 200) -> JSONResponse:
    body = {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}
    return JSONResponse(body, status_code=status)
