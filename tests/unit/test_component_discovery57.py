from __future__ import annotations

from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient
from api.main import app
from api.routers import retrieval


@pytest.mark.parametrize('enabled,installed_supported',[(True,True),(True,False),(False,True)])
def test_discovery_reports_build_capability_without_loading_or_claiming_a_ready_runtime(monkeypatch,tmp_path,enabled,installed_supported):
    def forbidden(*args,**kwargs):
        raise AssertionError('Discovery must not create or inspect the model runtime or user index')
    monkeypatch.setattr(retrieval,'LOCAL_SEMANTIC_COMPONENT_PRODUCT_ENABLED',enabled)
    monkeypatch.setattr(retrieval,'local_semantic_component_management_available',lambda:installed_supported)
    monkeypatch.setattr(retrieval,'get_local_semantic_component_service',forbidden)
    monkeypatch.setattr(retrieval,'get_settings',lambda:SimpleNamespace(db_dir=tmp_path/'unused-db'))
    response=TestClient(app).get('/api/retrieval/local-component/discovery')
    assert response.status_code==200
    payload=response.json()
    assert payload['schema_version']==1 and payload['default_mode']=='bm25'
    assert payload['install_available'] is installed_supported
    assert payload['show_mode_control'] is (enabled and installed_supported)
    assert payload['product_enabled'] is enabled
    assert payload['requires_status'] is False
    assert 'hybrid_local' not in payload and 'available_modes' not in payload
    assert payload['component']['library_content_uploaded'] is False
    assert not (tmp_path/'unused-db').exists()


@pytest.mark.parametrize('state,required',[('ready',False),('removing',True),('paused_by_user',True)])
def test_discovery_retains_restart_progress_without_instantiating_the_lifecycle(monkeypatch,tmp_path,state,required):
    import hashlib,sqlite3
    from kb.local_semantic_component_lifecycle_store import LocalSemanticComponentLifecycleStore
    path=tmp_path/'local_semantic_component_lifecycle.sqlite3'
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE local_semantic_component_jobs(state TEXT,updated_at REAL,created_at REAL)')
        db.execute('INSERT INTO local_semantic_component_jobs VALUES(?,1,1)',(state,))
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    def forbidden(*args,**kwargs):raise AssertionError('Discovery cannot instantiate the lifecycle or runtime')
    monkeypatch.setattr(retrieval,'get_settings',lambda:SimpleNamespace(db_dir=tmp_path))
    monkeypatch.setattr(retrieval,'get_local_semantic_component_service',forbidden)
    monkeypatch.setattr(LocalSemanticComponentLifecycleStore,'__init__',forbidden)
    response=TestClient(app).get('/api/retrieval/local-component/discovery')
    assert response.status_code==200 and response.json()['requires_status'] is required
    assert 'hybrid_local' not in response.json()
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before
