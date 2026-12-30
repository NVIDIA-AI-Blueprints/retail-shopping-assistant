# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from fastapi.testclient import TestClient

from src.main import create_app
from src.settings import Settings
from tests.fake_agent import SECRET


def test_health_reports_ok():
    app = create_app(Settings(public_base_url="https://shop.example.com", id_secret=SECRET))

    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
