from app.config import settings


def test_auth_bootstrap_login_and_role_permissions(client, monkeypatch):
    monkeypatch.setattr(settings, "auth_required", True)
    monkeypatch.setattr(settings, "jwt_secret", "test-secret-that-is-longer-than-thirty-two-characters")
    monkeypatch.setattr(settings, "bootstrap_admin_email", "admin@example.test")
    monkeypatch.setattr(settings, "bootstrap_admin_password", "Strong-test-password-123")

    unauthenticated = client.get("/api/v1/tickets")
    assert unauthenticated.status_code == 401

    created = client.post("/api/v1/auth/bootstrap", json={
        "email": "admin@example.test",
        "password": "Strong-test-password-123",
        "full_name": "ACSS Administrator",
    })
    assert created.status_code == 200
    assert created.json()["role"] == "Admin"

    login = client.post("/api/v1/auth/login", json={
        "email": "admin@example.test", "password": "Strong-test-password-123"
    })
    assert login.status_code == 200
    token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/v1/auth/me", headers=headers).json()["email"] == "admin@example.test"
    assert client.get("/api/v1/tickets", headers=headers).status_code == 200
    assert client.get("/api/v1/analytics/summary", headers=headers).status_code == 200
    assert client.post("/api/v1/auth/bootstrap", json={
        "email": "admin@example.test", "password": "Strong-test-password-123", "full_name": "Second Admin"
    }).status_code == 409


def test_auth_rejects_wrong_password(client, monkeypatch):
    monkeypatch.setattr(settings, "auth_required", True)
    monkeypatch.setattr(settings, "jwt_secret", "test-secret-that-is-longer-than-thirty-two-characters")
    monkeypatch.setattr(settings, "bootstrap_admin_email", "admin@example.test")
    monkeypatch.setattr(settings, "bootstrap_admin_password", "Strong-test-password-123")
    client.post("/api/v1/auth/bootstrap", json={
        "email": "admin@example.test", "password": "Strong-test-password-123", "full_name": "ACSS Admin"
    })
    response = client.post("/api/v1/auth/login", json={
        "email": "admin@example.test", "password": "wrong-password"
    })
    assert response.status_code == 401


def test_customer_is_restricted_to_own_external_tickets(client, monkeypatch):
    monkeypatch.setattr(settings, "auth_required", True)
    monkeypatch.setattr(settings, "jwt_secret", "test-secret-that-is-longer-than-thirty-two-characters")
    monkeypatch.setattr(settings, "bootstrap_admin_email", "admin@example.test")
    monkeypatch.setattr(settings, "bootstrap_admin_password", "Strong-test-password-123")
    client.post("/api/v1/auth/bootstrap", json={
        "email": "admin@example.test", "password": "Strong-test-password-123", "full_name": "Admin"
    })
    admin_token = client.post("/api/v1/auth/login", json={
        "email": "admin@example.test", "password": "Strong-test-password-123"
    }).json()["access_token"]
    admin_headers = {"Authorization": f"Bearer {admin_token}"}
    client.post("/api/v1/auth/users", headers=admin_headers, json={
        "email": "customer@example.test", "full_name": "Customer One",
        "password": "Customer-password-123", "role": "Customer"
    })
    internal = client.post("/api/v1/tickets", headers=admin_headers, json={
        "title": "Internal IT request", "description": "Employee VPN access is blocked.", "lane": "Internal"
    }).json()
    customer_token = client.post("/api/v1/auth/login", json={
        "email": "customer@example.test", "password": "Customer-password-123"
    }).json()["access_token"]
    customer_headers = {"Authorization": f"Bearer {customer_token}"}
    own = client.post("/api/v1/tickets", headers=customer_headers, json={
        "title": "My billing question", "description": "Please explain my monthly invoice.",
        "lane": "Internal", "requester_email": "someone-else@example.test"
    })
    assert own.status_code == 201
    assert own.json()["lane"] == "External"
    assert own.json()["requester_email"] == "customer@example.test"
    assert own.json()["ai_draft"] == ""
    assert own.json()["ai_generation_source"] == "hidden_for_customer"
    rows = client.get("/api/v1/tickets", headers=customer_headers).json()
    assert [row["reference"] for row in rows] == [own.json()["reference"]]
    assert client.get(f"/api/v1/tickets/{internal['reference']}", headers=customer_headers).status_code == 404
    assert client.patch(f"/api/v1/tickets/{own.json()['reference']}", headers=customer_headers, json={"status": "Resolved"}).status_code == 403


def test_last_admin_cannot_be_demoted_or_disabled(client, monkeypatch):
    monkeypatch.setattr(settings, "auth_required", True)
    monkeypatch.setattr(settings, "jwt_secret", "test-secret-that-is-longer-than-thirty-two-characters")
    monkeypatch.setattr(settings, "bootstrap_admin_email", "admin@example.test")
    monkeypatch.setattr(settings, "bootstrap_admin_password", "Strong-test-password-123")
    created = client.post("/api/v1/auth/bootstrap", json={
        "email": "admin@example.test", "password": "Strong-test-password-123", "full_name": "Admin"
    }).json()
    token = client.post("/api/v1/auth/login", json={
        "email": "admin@example.test", "password": "Strong-test-password-123"
    }).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert client.patch(f"/api/v1/auth/users/{created['id']}", headers=headers, json={"is_active": False}).status_code == 422
    assert client.patch(f"/api/v1/auth/users/{created['id']}", headers=headers, json={"role": "Support Agent"}).status_code == 422
