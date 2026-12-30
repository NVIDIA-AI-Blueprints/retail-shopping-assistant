# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import time

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import Depends
from fastapi.testclient import TestClient

from src.main import create_app
from src.session import Session, require_session
from src.settings import Settings
from tests.fake_agent import CLIENT_ID, SECRET, STORE, FakeAgent


async def _public(host: str) -> list[str]:
    return ["93.184.215.14"]


def _client(agent: FakeAgent, *, resolve=_public, allowed=(CLIENT_ID,)) -> TestClient:
    settings = Settings(public_base_url=STORE, allowed_agents=frozenset(allowed), id_secret=SECRET)
    app = create_app(
        settings, agent_http=httpx.AsyncClient(transport=agent.transport()), resolve=resolve
    )

    @app.post("/poppy/conversations")
    async def probe(session: Session = Depends(require_session)) -> dict:
        return {"client_id": session.client_id, "sub": session.user_id, "sid": session.sid}

    # Ahead of the real route at the same path, so the test sees the verified Session.
    app.router.routes.insert(0, app.router.routes.pop())
    return TestClient(app)


def _post(client: TestClient, token: str | None, *, version: str | None = "1.0", **headers):
    if token is not None:
        headers["Poppy-Session"] = token
    if version is not None:
        headers["Poppy-Version"] = version
    return client.post("/poppy/conversations", headers=headers)


def _refused(response) -> str:
    assert response.status_code == 400, response.text
    assert response.json()["error"] == "invalid_session"
    return response.json().get("error_description", "")


@pytest.fixture
def agent() -> FakeAgent:
    return FakeAgent()


def test_valid_session_is_accepted(agent):
    response = _post(_client(agent), agent.session_jwt())

    assert response.status_code == 200, response.text
    assert response.json() == {
        "client_id": CLIENT_ID,
        "sub": "usr_Q7c1vK",
        "sid": "Yx2b7Qd_Kp8mR3vT1nWc4A",
    }


def test_delegation_signed_with_ps384_is_accepted(agent):
    token = agent.session_jwt(delegation=agent.delegation(alg="PS384"))

    assert _post(_client(agent), token).status_code == 200


def test_agent_keys_are_cached(agent):
    client = _client(agent)
    _post(client, agent.session_jwt())
    _post(client, agent.session_jwt())

    assert len(agent.fetches) == 2  # metadata and keys, once


@pytest.mark.parametrize("version", [None, "", "2.0", "1", "one"])
def test_missing_or_incompatible_version_is_refused(agent, version):
    response = _post(_client(agent), agent.session_jwt(), version=version)

    assert response.status_code == 400
    assert response.json() == {"error": "version_unsupported"}


def test_later_1x_version_is_compatible(agent):
    assert _post(_client(agent), agent.session_jwt(), version="1.3").status_code == 200


def test_missing_session_header_is_refused(agent):
    assert "missing" in _refused(_post(_client(agent), None))


def test_access_token_is_refused(agent):
    response = _post(_client(agent), agent.session_jwt(), Authorization="Bearer abc")

    assert "signed-out" in _refused(response)


def test_unlisted_agent_is_refused_without_fetching_anything(agent, caplog):
    response = _post(_client(agent, allowed=()), agent.session_jwt())

    assert "not accepted" in _refused(response)
    assert agent.fetches == []
    assert f"agent not accepted: '{CLIENT_ID}'" in caplog.text


def test_private_agent_address_is_refused(agent):
    async def loopback(host: str) -> list[str]:
        return ["127.0.0.1"]

    assert "public" in _refused(_post(_client(agent, resolve=loopback), agent.session_jwt()))
    assert agent.fetches == []


def test_metadata_redirect_is_not_followed(agent):
    def redirect(request: httpx.Request) -> httpx.Response:
        agent.fetches.append(str(request.url))
        return httpx.Response(302, headers={"Location": "https://elsewhere.example/a.json"})

    settings = Settings(
        public_base_url=STORE, allowed_agents=frozenset({CLIENT_ID}), id_secret=SECRET
    )
    app = create_app(
        settings,
        agent_http=httpx.AsyncClient(transport=httpx.MockTransport(redirect)),
        resolve=_public,
    )

    assert "302" in _refused(_post(TestClient(app), agent.session_jwt()))
    assert agent.fetches == [CLIENT_ID]


def test_metadata_naming_another_client_id_is_refused(agent):
    agent.metadata["client_id"] = "https://agent.example/other.json"

    assert "client_id" in _refused(_post(_client(agent), agent.session_jwt()))


@pytest.mark.parametrize(
    "jwks_uri", ["http://agent.example/jwks.json", "https://keys.elsewhere.example/jwks.json"]
)
def test_jwks_uri_must_be_https_on_the_agent_host(agent, jwks_uri):
    agent.metadata["jwks_uri"] = jwks_uri

    assert "jwks_uri" in _refused(_post(_client(agent), agent.session_jwt()))


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ({"typ": "JWT"}, "typ"),
        ({"poppy_dlg": None}, "poppy_dlg"),
    ],
)
def test_bad_session_header_is_refused(agent, header, expected):
    assert expected in _refused(_post(_client(agent), agent.session_jwt(header=header)))


def test_delegation_with_unknown_kid_is_refused(agent):
    token = agent.session_jwt(delegation=agent.delegation(header={"kid": "nope"}))

    assert "kid" in _refused(_post(_client(agent), token))


def test_delegation_signed_by_another_key_is_refused(agent):
    agent.root_key = ec.generate_private_key(ec.SECP256R1())  # jwks still has the old key

    _refused(_post(_client(agent), agent.session_jwt()))


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"header": {"typ": "JWT"}}, "typ"),
        ({"iss": "https://other.example/agent.json"}, "iss"),
        ({"exp": int(time.time()) + 25 * 3600}, "24 hours"),
        ({"iat": int(time.time()) - 7200, "exp": int(time.time()) - 60}, "Expired"),
        ({"cnf": {"jwk": {"kty": "EC", "crv": "P-256", "x": "a", "y": "b", "d": "c"}}}, "cnf"),
    ],
)
def test_bad_delegation_is_refused(agent, change, expected):
    token = agent.session_jwt(delegation=agent.delegation(**change))

    assert expected in _refused(_post(_client(agent), token))


def test_session_signed_by_a_key_the_delegation_does_not_name_is_refused(agent):
    other = ec.generate_private_key(ec.SECP256R1())

    _refused(_post(_client(agent), agent.session_jwt(signing_key=other)))


def test_kid_that_is_not_the_delegated_thumbprint_is_refused(agent):
    token = agent.session_jwt(header={"kid": "not-the-thumbprint"})

    assert "thumbprint" in _refused(_post(_client(agent), token))


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        ({"aud": "https://other-shop.example.com"}, "Audience"),
        ({"aud": [STORE]}, "single string"),
        ({"htm": "GET"}, "htm/htu"),
        ({"htu": f"{STORE}/poppy/conversations/cnv_1/messages"}, "htm/htu"),
        ({"htu": "https://shop.example.com:8443/poppy/conversations"}, "htm/htu"),
        ({"iat": int(time.time()) - 120}, "iat"),
        ({"ath": "abc"}, "ath"),
        ({"sid": "has spaces"}, "sid"),
    ],
)
def test_bad_session_claims_are_refused(agent, claims, expected):
    assert expected in _refused(_post(_client(agent), agent.session_jwt(**claims)))


@pytest.mark.parametrize("claim", ["sid", "sub", "htm", "htu", "jti", "iat"])
def test_missing_session_claim_is_refused(agent, claim):
    _refused(_post(_client(agent), agent.session_jwt(drop=(claim,))))
