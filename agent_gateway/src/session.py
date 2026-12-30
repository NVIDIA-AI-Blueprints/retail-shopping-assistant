# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verifies the Poppy-Session header (Poppy 1.0, sections 5.2 and 5.3).

Signed-out Sessions only: a request that carries an access token is refused.
Only agents listed in ALLOWED_AGENTS are fetched or accepted, so an unknown
`iss` never makes the gateway reach out to a URL it names.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import ipaddress
import json
import logging
import re
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx
import jwt
from fastapi import Request
from jwt import PyJWK

from . import trace
from .errors import PoppyError
from .settings import Settings

log = logging.getLogger("poppy.session")

SESSION_TYP = "poppy-session+jwt"
DELEGATION_TYP = "poppy-delegation+jwt"
DELEGATION_ALGS = frozenset({"ES256", "PS384"})
MAX_DELEGATION_LIFETIME_S = 24 * 3600
SESSION_CLAIMS = ["iss", "aud", "sid", "sub", "htm", "htu", "iat", "jti"]
MAX_DOCUMENT_BYTES = 64 * 1024
FETCH_TIMEOUT_S = 5.0
URL_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,256}$")
POPPY_VERSION = re.compile(r"^(\d+)\.(\d+)$")

Resolver = Callable[[str], Awaitable[list[str]]]


class InvalidSession(Exception):
    pass


@dataclass(frozen=True)
class Session:
    client_id: str
    user_id: str
    sid: str
    agent_id: str | None = None

    @property
    def owner(self) -> tuple[str, str]:
        """Conversations belong to the agent and the User ID (spec 8.2), not the Session."""
        return (self.client_id, self.user_id)


async def resolve_host(host: str) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def jwk_thumbprint(jwk: dict) -> str:
    """RFC 7638 thumbprint of an EC public key."""
    members = {k: jwk[k] for k in ("crv", "kty", "x", "y")}
    canonical = json.dumps(members, separators=(",", ":"), sort_keys=True).encode()
    return base64.urlsafe_b64encode(hashlib.sha256(canonical).digest()).rstrip(b"=").decode()


class AgentDirectory:
    """Fetches an agent's client metadata and public keys (spec 4.1), with a cache."""

    def __init__(
        self, client: httpx.AsyncClient, ttl_s: int, resolve: Resolver = resolve_host
    ) -> None:
        self._client = client
        self._ttl_s = ttl_s
        self._resolve = resolve
        self._cache: dict[str, tuple[float, list[dict]]] = {}

    async def keys(self, client_id: str, *, refresh: bool = False) -> list[dict]:
        hit = self._cache.get(client_id)
        if hit and not refresh and hit[0] > time.monotonic():
            return hit[1]
        meta = await self._get_json(client_id)
        if meta.get("client_id") != client_id:
            raise InvalidSession("client metadata client_id does not match iss")
        jwks_uri = meta.get("jwks_uri")
        if not isinstance(jwks_uri, str) or urlsplit(jwks_uri).scheme != "https":
            raise InvalidSession("client metadata jwks_uri must be an https URL")
        if urlsplit(jwks_uri).hostname != urlsplit(client_id).hostname:
            raise InvalidSession("jwks_uri is not on the client_id's host")
        keys = (await self._get_json(jwks_uri)).get("keys")
        if not isinstance(keys, list):
            raise InvalidSession("jwks_uri has no keys list")
        keys = [k for k in keys if isinstance(k, dict)]
        self._cache[client_id] = (time.monotonic() + self._ttl_s, keys)
        return keys

    async def _get_json(self, url: str) -> dict:
        """GET without redirects (CIMD), only to public addresses (spec 3), size-capped."""
        host = urlsplit(url).hostname
        if urlsplit(url).scheme != "https" or not host:
            raise InvalidSession("agent URLs must be https")
        try:
            addresses = await self._resolve(host)
        except OSError:
            raise InvalidSession(f"{host} does not resolve") from None
        if not addresses or not all(_is_public(a) for a in addresses):
            raise InvalidSession(f"{host} is not a public address")
        body = bytearray()
        try:
            async with self._client.stream(
                "GET", url, follow_redirects=False, timeout=FETCH_TIMEOUT_S
            ) as resp:
                if resp.status_code != 200:
                    raise InvalidSession(f"GET {url} returned HTTP {resp.status_code}")
                async for chunk in resp.aiter_bytes():
                    body += chunk
                    if len(body) > MAX_DOCUMENT_BYTES:
                        raise InvalidSession(f"{url} is larger than {MAX_DOCUMENT_BYTES} bytes")
        except httpx.HTTPError as exc:
            raise InvalidSession(f"GET {url} failed: {type(exc).__name__}") from None
        try:
            doc = json.loads(body)
        except ValueError:
            raise InvalidSession(f"{url} is not JSON") from None
        if not isinstance(doc, dict):
            raise InvalidSession(f"{url} is not a JSON object")
        return doc


class SessionVerifier:
    def __init__(self, settings: Settings, directory: AgentDirectory) -> None:
        self._settings = settings
        self._directory = directory

    async def verify(
        self, token: str | None, *, method: str, path: str, has_authorization: bool
    ) -> Session:
        if not token:
            raise InvalidSession("missing Poppy-Session header")
        if has_authorization:
            raise InvalidSession("this store offers signed-out Sessions only")
        try:
            return await self._verify(token, method, path)
        except jwt.PyJWTError as exc:
            raise InvalidSession(f"{type(exc).__name__}: {exc}") from None

    async def _verify(self, token: str, method: str, path: str) -> Session:
        header = jwt.get_unverified_header(token)
        if header.get("typ") != SESSION_TYP or header.get("alg") != "ES256":
            raise InvalidSession("Session JWT must be typ poppy-session+jwt, alg ES256")
        delegation, kid = header.get("poppy_dlg"), header.get("kid")
        if not isinstance(delegation, str) or not isinstance(kid, str):
            raise InvalidSession("Session JWT header needs kid and poppy_dlg")

        iss = jwt.decode(token, options={"verify_signature": False}).get("iss")
        if not isinstance(iss, str) or iss not in self._settings.allowed_agents:
            # The operator learns a new agent's client_id from this line (README).
            log.warning("agent not accepted: %r", iss)
            raise InvalidSession("agent not accepted")

        delegated_jwk = await self._verify_delegation(delegation, iss)
        if kid != jwk_thumbprint(delegated_jwk):
            raise InvalidSession("kid is not the delegated key's thumbprint")
        claims = jwt.decode(
            token,
            PyJWK(delegated_jwk, algorithm="ES256").key,
            algorithms=["ES256"],
            audience=self._settings.company_id,
            leeway=self._settings.iat_window_s,
            options={"require": SESSION_CLAIMS},
        )

        if not isinstance(claims["aud"], str):
            raise InvalidSession("aud must be a single string")
        if claims["iss"] != iss:
            raise InvalidSession("iss changed between reads")
        if claims["htm"] != method or claims["htu"] != f"{self._settings.public_base_url}{path}":
            raise InvalidSession("htm/htu do not match the request")
        if not isinstance(claims["iat"], int | float) or (
            abs(time.time() - claims["iat"]) > self._settings.iat_window_s
        ):
            raise InvalidSession("iat is outside the acceptance window")
        if "ath" in claims:
            raise InvalidSession("ath present on a signed-out request")
        sid, sub, agent_id = claims["sid"], claims["sub"], claims.get("agent_id")
        if not isinstance(sid, str) or not URL_SAFE_ID.match(sid):
            raise InvalidSession("sid must be 1-256 URL-safe characters")
        if not isinstance(sub, str) or not 0 < len(sub) <= 256:
            raise InvalidSession("sub must be a string of 1-256 characters")
        if agent_id is not None and (not isinstance(agent_id, str) or len(agent_id) > 256):
            raise InvalidSession("agent_id must be a string of at most 256 characters")
        return Session(client_id=iss, user_id=sub, sid=sid, agent_id=agent_id)

    async def _verify_delegation(self, delegation: str, iss: str) -> dict:
        """Spec 5.2, Delegated keys: returns the delegated public key it vouches for."""
        header = jwt.get_unverified_header(delegation)
        alg, kid = header.get("alg"), header.get("kid")
        if header.get("typ") != DELEGATION_TYP:
            raise InvalidSession("delegation typ must be poppy-delegation+jwt")
        if alg not in DELEGATION_ALGS or not isinstance(kid, str):
            raise InvalidSession("delegation needs alg ES256 or PS384 and a kid")

        signer = _key_with_kid(await self._directory.keys(iss), kid)
        if signer is None:  # the agent may have rotated keys since they were cached
            signer = _key_with_kid(await self._directory.keys(iss, refresh=True), kid)
        if signer is None:
            raise InvalidSession("delegation kid is not in the agent's jwks_uri")

        claims = jwt.decode(
            delegation,
            PyJWK(signer, algorithm=alg).key,
            algorithms=[alg],
            options={"require": ["iss", "iat", "exp", "cnf"], "verify_aud": False},
        )
        if claims["iss"] != iss:
            raise InvalidSession("delegation iss does not match the Session JWT")
        if claims["exp"] - claims["iat"] > MAX_DELEGATION_LIFETIME_S:
            raise InvalidSession("delegation lasts longer than 24 hours")
        cnf = claims["cnf"]
        jwk = cnf.get("jwk") if isinstance(cnf, dict) else None
        if (
            not isinstance(jwk, dict)
            or jwk.get("kty") != "EC"
            or jwk.get("crv") != "P-256"
            or "d" in jwk
            or not all(isinstance(jwk.get(k), str) for k in ("x", "y"))
        ):
            raise InvalidSession("delegation cnf.jwk must be a public P-256 key")
        return {k: jwk[k] for k in ("kty", "crv", "x", "y")}


def _key_with_kid(keys: list[dict], kid: str) -> dict | None:
    return next((k for k in keys if k.get("kid") == kid), None)


def check_version(value: str | None) -> None:
    """Spec 3.4: this store serves 1.0, which any 1.x Personal Agent is compatible with."""
    match = POPPY_VERSION.match((value or "").strip())
    if not match or int(match.group(1)) != 1:
        raise PoppyError(400, "version_unsupported")


async def require_session(request: Request) -> Session:
    """FastAPI dependency for every /poppy/ route: version, then Session (spec 3.4, 5.3)."""
    check_version(request.headers.get("poppy-version"))
    verifier: SessionVerifier = request.app.state.session_verifier
    try:
        session = await verifier.verify(
            request.headers.get("poppy-session"),
            method=request.method,
            path=request.url.path,
            has_authorization="authorization" in request.headers,
        )
    except InvalidSession as exc:
        log.warning("invalid_session: %s", exc)
        trace.note(request, agent=_unverified_iss(request), reason=str(exc))
        raise PoppyError(400, "invalid_session", str(exc)) from None
    log.info("session client_id=%s sid=%s", session.client_id, session.sid)
    trace.note(request, agent=session.client_id, shopper=trace.shopper(session.user_id))
    return session


def _unverified_iss(request: Request) -> str:
    """For the trace only: who the refused request claims to be."""
    try:
        iss = jwt.decode(
            request.headers.get("poppy-session", ""), options={"verify_signature": False}
        ).get("iss")
    except jwt.PyJWTError:
        return "unreadable"
    return f"{iss}(unverified)" if isinstance(iss, str) else "unknown"
