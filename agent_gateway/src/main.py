# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent gateway: the store's tools for agents, and, when it has a public
address, a front door for shoppers' personal agents speaking the Personal
Agent Protocol 1.0."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response

from . import trace
from .api import router, shopper_turns
from .checkout import CheckoutLinks, LinkInvalid, cart_page, expired_page, unavailable_page
from .conversations import Conversations
from .errors import install_error_handler
from .identity import Identities
from .mcp import McpServer
from .ratelimit import RateLimits
from .session import AgentDirectory, Resolver, SessionVerifier, require_session, resolve_host
from .settings import Settings
from .shop import Shop
from .store import Store
from .tools import INSTRUCTIONS, MCP_DESCRIPTION, Caller, store_tools

log = logging.getLogger("poppy")

#: Agents cache poppy.json by its headers (spec 3); an agent refetches it anyway
#: when the store rejects its Poppy version.
DISCOVERY_CACHE_CONTROL = "public, max-age=300"


def create_app(
    settings: Settings | None = None,
    *,
    agent_http: httpx.AsyncClient | None = None,
    shop_http: httpx.AsyncClient | None = None,
    resolve: Resolver = resolve_host,
    store: Store | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    store = store or Store(settings.catalog_retriever_url, settings.memory_retriever_url)
    agent_http = agent_http or httpx.AsyncClient()
    shop_http = shop_http or httpx.AsyncClient()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await agent_http.aclose()
        await shop_http.aclose()

    app = FastAPI(title="Agent gateway", version="0.1.0", lifespan=lifespan)
    install_error_handler(app)
    app.middleware("http")(
        RateLimits(
            per_caller=settings.rate_limit_per_minute,
            chat_per_caller=settings.chat_rate_limit_per_minute,
            chat_total=settings.chat_rate_limit_total_per_minute,
            client_ip_header=settings.client_ip_header,
        )
    )
    trace.enable()
    app.middleware("http")(trace.middleware)
    identities: Identities | None = None
    links: CheckoutLinks | None = None
    if settings.public_base_url:
        identities, links = _front_door(app, settings, store, agent_http, shop_http, resolve)
    else:
        log.info("PUBLIC_BASE_URL is unset: no Poppy, checkout links or cart tokens")

    mcp = McpServer(
        settings.store_name,
        app.version,
        INSTRUCTIONS,
        store_tools(store, identities, links, settings.image_base_url),
        origin=settings.public_base_url,
    )

    @app.post("/mcp")
    async def mcp_endpoint(request: Request) -> Response:
        """A Poppy agent's calls use its shopper's cart; a bad Session is refused, not ignored."""
        caller = Caller()
        trace.note(request, agent="anonymous")
        if identities and "poppy-session" in request.headers:
            session = await require_session(request)
            caller = Caller(cart=identities.poppy_cart(session.owner))
        return await mcp.handle(request, caller)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


def _front_door(
    app: FastAPI,
    settings: Settings,
    store: Store,
    agent_http: httpx.AsyncClient,
    shop_http: httpx.AsyncClient,
    resolve: Resolver,
) -> tuple[Identities, CheckoutLinks]:
    """The routes only a gateway with a public address serves."""
    if not settings.allowed_agents:
        log.warning("ALLOWED_AGENTS is empty: every Poppy request will be refused")
    app.state.session_verifier = SessionVerifier(
        settings, AgentDirectory(agent_http, settings.agent_cache_ttl_s, resolve)
    )
    shop = Shop(
        shop_http,
        settings.orchestrator_url,
        turn_timeout_s=settings.turn_timeout_s,
        image_base_url=settings.image_base_url,
    )
    identities = Identities(settings.id_secret)
    app.state.conversations = Conversations(shopper_turns(shop, identities))
    app.state.checkout_links = links = CheckoutLinks(
        settings.id_secret, settings.public_base_url, settings.checkout_link_ttl_s
    )
    app.include_router(router)

    @app.get("/cart/{token}", response_class=HTMLResponse)
    def checkout(token: str) -> HTMLResponse:
        """The cart a checkout link names, read-only; the token is the only credential."""
        headers = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
        try:
            cart_key = links.cart_key(token)
        except LinkInvalid:
            return HTMLResponse(expired_page(settings.store_name), 404, headers)
        result = store.cart(cart_key)
        if not result.ok or result.cart is None:
            return HTMLResponse(unavailable_page(settings.store_name), 503, headers)
        return HTMLResponse(cart_page(settings.store_name, result.cart), 200, headers)

    @app.get("/.well-known/poppy.json")
    async def poppy_json(response: Response) -> dict:
        """Signed-out Sessions only (no `auth`): the conversation and the MCP tools (spec 3.1)."""
        response.headers["Cache-Control"] = DISCOVERY_CACHE_CONTROL
        return {
            "protocol_version": "1.0",
            "organization": {"name": settings.store_name, "domain": settings.domain},
            "agent": {
                "protocols": [
                    {
                        "type": "poppy",
                        "endpoint": f"{settings.public_base_url}/poppy/conversations",
                        "description": settings.agent_description,
                    }
                ]
            },
            "apis": [
                {
                    "type": "mcp",
                    "url": f"{settings.public_base_url}/mcp",
                    "description": MCP_DESCRIPTION,
                }
            ],
            "web": {"disabled": True},
        }

    return identities, links
