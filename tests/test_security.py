"""Security checks without loading model weights or starting inference threads."""
import asyncio
import types

import httpx
import pytest

from server.app import create_app
from bench import env_probe


@pytest.mark.parametrize('enabled,token,host,authorization,status', [
    (None, None, '127.0.0.1', None, 403),
    ('0', None, '127.0.0.1', None, 403),
    ('1', None, '127.0.0.1', None, 200),
    ('TRUE', None, '::1', None, 200),
    ('YeS', None, 'localhost', None, 200),
    ('1', None, 'testclient', None, 200),
    ('1', None, '192.0.2.1', None, 403),
    ('1', 'secret', '127.0.0.1', None, 401),
    ('1', 'secret', '127.0.0.1', 'Bearer wrong', 401),
    ('1', 'secret', '127.0.0.1', 'Basic secret', 401),
    ('1', 'secret', '192.0.2.1', 'Bearer secret', 200),
])
def test_admin_access(monkeypatch, enabled, token, host, authorization, status):
    for key, value in [('LSB_ENABLE_ADMIN', enabled), ('LSB_ADMIN_TOKEN', token)]:
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    async def check():
        calls = []
        def configure(cfg):
            calls.append(cfg)
            return {'max_queue_size': cfg.max_queue_size}
        app = create_app(types.SimpleNamespace(configure=configure))
        transport = httpx.ASGITransport(app=app, client=(host, 123))
        async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
            headers = {'Authorization': authorization} if authorization else {}
            response = await client.post('/admin/config', json={'max_queue_size': 3}, headers=headers)
        assert response.status_code == status
        assert len(calls) == (1 if status == 200 else 0)
        if enabled in (None, '0'):
            assert response.json() == {'detail': 'admin endpoint disabled'}
    asyncio.run(check())


def test_python_executable_privacy(monkeypatch, tmp_path):
    monkeypatch.setattr(env_probe, 'REPO', tmp_path)
    monkeypatch.setattr(env_probe.sys, 'executable', str(tmp_path / '.venv' / 'Scripts' / 'python.exe'))
    assert env_probe._python_executable() == '<repo>/.venv/Scripts/python.exe'
    monkeypatch.setattr(env_probe.sys, 'executable', str(tmp_path.parent / 'private-user' / 'python.exe'))
    assert env_probe._python_executable() == '<python-env>/python.exe'


def test_admin_headers_omit_empty_bearer(monkeypatch):
    from bench import loadgen_http, smoke_ci

    monkeypatch.delenv('LSB_ADMIN_TOKEN', raising=False)
    assert smoke_ci._admin_headers() == {}
    assert loadgen_http._admin_headers() == {}

    monkeypatch.setenv('LSB_ADMIN_TOKEN', '   ')
    assert smoke_ci._admin_headers() == {}
    assert loadgen_http._admin_headers() == {}

    monkeypatch.setenv('LSB_ADMIN_TOKEN', 'tok-123')
    assert smoke_ci._admin_headers() == {'Authorization': 'Bearer tok-123'}
    assert loadgen_http._admin_headers() == {'Authorization': 'Bearer tok-123'}
