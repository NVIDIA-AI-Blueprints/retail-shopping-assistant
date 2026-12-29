# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gateway settings, read once from the environment at startup."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

from .identity import MIN_SECRET_BYTES

DEFAULT_STORE_NAME = "NVIDIA Retail Shopping Assistant (demo)"
DEFAULT_AGENT_DESCRIPTION = (
    "Find products by description, get styling advice, and keep a cart. "
    "Demo catalog; this store does not take orders."
)


class SettingsError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    #: None runs the gateway for internal callers only, with no Poppy front door.
    public_base_url: str | None = None
    store_name: str = DEFAULT_STORE_NAME
    agent_description: str = DEFAULT_AGENT_DESCRIPTION
    allowed_agents: frozenset[str] = frozenset()
    iat_window_s: int = 60
    agent_cache_ttl_s: int = 300
    id_secret: str = ""
    orchestrator_url: str = "http://orchestrator:8009"
    turn_timeout_s: int = 180
    image_base_url: str | None = None
    catalog_retriever_url: str = "http://catalog-retriever:8010"
    memory_retriever_url: str = "http://memory-retriever:8011"
    checkout_link_ttl_s: int = 86400
    rate_limit_per_minute: int = 120
    chat_rate_limit_per_minute: int = 20
    chat_rate_limit_total_per_minute: int = 200
    #: The header a trusted proxy in front sets to the client's address, such as
    #: `CF-Connecting-IP`; None uses the connection's address.
    client_ip_header: str | None = None

    @property
    def domain(self) -> str:
        """`organization.domain` (spec 3.1): the serving host, with its port unless 443."""
        return urlsplit(self.public_base_url).netloc

    @property
    def company_id(self) -> str:
        """The Company identifier without an OAuth issuer (spec 3.2); every Session `aud`."""
        return self.public_base_url

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        public_base_url = _public_base_url(env.get("PUBLIC_BASE_URL", ""))
        return cls(
            public_base_url=public_base_url,
            store_name=env.get("STORE_NAME") or DEFAULT_STORE_NAME,
            agent_description=env.get("AGENT_DESCRIPTION") or DEFAULT_AGENT_DESCRIPTION,
            allowed_agents=_allowed_agents(env.get("ALLOWED_AGENTS", "")),
            iat_window_s=_positive_int(env, "IAT_WINDOW_S", 60),
            agent_cache_ttl_s=_positive_int(env, "AGENT_CACHE_TTL_S", 300),
            id_secret=_id_secret(env.get("POPPY_ID_SECRET", "")) if public_base_url else "",
            orchestrator_url=env.get("ORCHESTRATOR_URL") or "http://orchestrator:8009",
            turn_timeout_s=_positive_int(env, "TURN_TIMEOUT_S", 180),
            image_base_url=_image_base_url(env.get("PRODUCT_IMAGE_BASE_URL", "")),
            catalog_retriever_url=env.get("CATALOG_RETRIEVER_URL")
            or "http://catalog-retriever:8010",
            memory_retriever_url=env.get("MEMORY_RETRIEVER_URL") or "http://memory-retriever:8011",
            checkout_link_ttl_s=_positive_int(env, "CHECKOUT_LINK_TTL_S", 86400),
            rate_limit_per_minute=_positive_int(env, "RATE_LIMIT_PER_MINUTE", 120),
            chat_rate_limit_per_minute=_positive_int(env, "CHAT_RATE_LIMIT_PER_MINUTE", 20),
            chat_rate_limit_total_per_minute=_positive_int(
                env, "CHAT_RATE_LIMIT_TOTAL_PER_MINUTE", 200
            ),
            client_ip_header=env.get("CLIENT_IP_HEADER", "").strip() or None,
        )


def _public_base_url(raw: str) -> str | None:
    """`https://host[:port]`, lowercase host, no path, no trailing slash; None if unset."""
    raw = raw.strip()
    if not raw:
        return None
    parts = urlsplit(raw)
    if parts.scheme != "https":
        raise SettingsError("PUBLIC_BASE_URL must be an https URL")
    if not parts.hostname or parts.username or parts.password:
        raise SettingsError("PUBLIC_BASE_URL must name a host and nothing else")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise SettingsError("PUBLIC_BASE_URL must not have a path, query or fragment")
    port = parts.port
    netloc = parts.hostname if port in (None, 443) else f"{parts.hostname}:{port}"
    return f"https://{netloc}"


def _allowed_agents(raw: str) -> frozenset[str]:
    """Comma-separated `client_id` URLs, compared exactly as the agent sends them."""
    agents = frozenset(a.strip() for a in raw.split(",") if a.strip())
    for agent in agents:
        if urlsplit(agent).scheme != "https":
            raise SettingsError(f"ALLOWED_AGENTS entries must be https URLs: {agent}")
    return agents


def _id_secret(raw: str) -> str:
    if len(raw.encode()) < MIN_SECRET_BYTES:
        raise SettingsError(
            f"POPPY_ID_SECRET is required with PUBLIC_BASE_URL: at least {MIN_SECRET_BYTES} "
            "random bytes, "
            "e.g. from `openssl rand -hex 32`"
        )
    return raw


def _image_base_url(raw: str) -> str | None:
    raw = raw.strip().rstrip("/")
    if not raw:
        return None
    if urlsplit(raw).scheme != "https":
        raise SettingsError("PRODUCT_IMAGE_BASE_URL must be an https URL")
    return raw


def _positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise SettingsError(f"{name} must be a whole number") from None
    if value <= 0:
        raise SettingsError(f"{name} must be positive")
    return value
