# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A personal agent for tests: its client metadata, keys, delegations and Session JWTs."""

from __future__ import annotations

import json
import secrets
import time

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from jwt.algorithms import ECAlgorithm, RSAAlgorithm

from src.session import jwk_thumbprint

CLIENT_ID = "https://agent.example/agent.json"
JWKS_URI = "https://agent.example/jwks.json"
STORE = "https://shop.example.com"
SECRET = "s" * 32


def _public_jwk(private_key, kid: str | None = None) -> dict:
    algorithm = RSAAlgorithm if isinstance(private_key, rsa.RSAPrivateKey) else ECAlgorithm
    jwk = json.loads(algorithm.to_jwk(private_key.public_key()))
    if kid:
        jwk["kid"] = kid
    return jwk


class FakeAgent:
    def __init__(self) -> None:
        self.client_id = CLIENT_ID
        self.root_key = ec.generate_private_key(ec.SECP256R1())
        self.root_kid = "root-1"
        self.rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.rsa_kid = "root-rsa"
        self.delegated_key = ec.generate_private_key(ec.SECP256R1())
        self.metadata = {"client_id": CLIENT_ID, "jwks_uri": JWKS_URI}
        self.jwks = {
            "keys": [
                _public_jwk(self.root_key, self.root_kid),
                _public_jwk(self.rsa_key, self.rsa_kid),
            ]
        }
        self.fetches: list[str] = []

    @property
    def delegated_jwk(self) -> dict:
        return _public_jwk(self.delegated_key)

    def delegation(self, *, alg: str = "ES256", header: dict | None = None, **claims) -> str:
        now = int(time.time())
        payload = {
            "iss": self.client_id,
            "cnf": {"jwk": self.delegated_jwk},
            "iat": now,
            "exp": now + 6 * 3600,
            "jti": secrets.token_urlsafe(12),
        }
        payload.update(claims)
        key, kid = (
            (self.rsa_key, self.rsa_kid) if alg == "PS384" else (self.root_key, self.root_kid)
        )
        headers = {"typ": "poppy-delegation+jwt", "kid": kid, **(header or {})}
        return jwt.encode(payload, key, algorithm=alg, headers=headers)

    def session_jwt(
        self,
        method: str = "POST",
        path: str = "/poppy/conversations",
        *,
        delegation: str | None = None,
        header: dict | None = None,
        signing_key=None,
        drop: tuple[str, ...] = (),
        **claims,
    ) -> str:
        payload = {
            "iss": self.client_id,
            "aud": STORE,
            "sid": "Yx2b7Qd_Kp8mR3vT1nWc4A",
            "sub": "usr_Q7c1vK",
            "htm": method,
            "htu": f"{STORE}{path}",
            "iat": int(time.time()),
            "jti": secrets.token_urlsafe(12),
        }
        payload.update(claims)
        for name in drop:
            payload.pop(name, None)
        headers = {
            "typ": "poppy-session+jwt",
            "kid": jwk_thumbprint(self.delegated_jwk),
            "poppy_dlg": delegation or self.delegation(),
            **(header or {}),
        }
        return jwt.encode(
            payload, signing_key or self.delegated_key, algorithm="ES256", headers=headers
        )

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            self.fetches.append(url)
            if url == CLIENT_ID:
                return httpx.Response(200, json=self.metadata)
            if url == JWKS_URI:
                return httpx.Response(200, json=self.jwks)
            return httpx.Response(404)

        return httpx.MockTransport(handler)
