"""Run with pytest tests; all records use disposable temporary databases."""
import os
import sys
from pathlib import Path
import tempfile
import pytest
from fastapi.testclient import TestClient
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ['BARANGAY_DB']=str(Path(tempfile.gettempdir())/'barangay_import_check.sqlite3')
import main

ORIGIN={'Origin':'http://testserver'}
PASSWORD='Fictional-test-password-42!'
@pytest.fixture
def setup(tmp_path,monkeypatch):
    monkeypatch.setattr(main,'DB',tmp_path/'test.sqlite3')
    main.initialize()
    with main.connect() as db:
        db.execute("INSERT INTO users(username,password,role,created) VALUES(?,?,'admin',?)",('staff',main.PASSWORDS.hash(PASSWORD),main.now()))
    with TestClient(main.app,headers=ORIGIN) as c:
        yield c

def login(c,staff=False,name='resident'):
    if not staff:c.post('/api/register',json={'username':name,'password':PASSWORD})
    r=c.post('/api/admin/login' if staff else '/api/login',json={'username':'staff' if staff else name,'password':PASSWORD})
    assert r.status_code==200,r.text
    c.headers['X-CSRF-Token']=r.json()['csrf']

def submit(c):
    r=c.post('/api/complaints',json={'description':'The streetlight beside the fictional covered court is broken. Please inspect it.','location':'Purok test','ongoing':'Yes'})
    assert r.status_code==201,r.text
    return r.json()['id']

def test_clarification_and_history(setup):
    c=setup;login(c);cid=submit(c)
    initial=c.get(f'/api/complaints/{cid}').json()
    assert 'label' not in initial['versions'][0]
    login(c,True)
    r=c.post(f'/api/complaints/{cid}/review',json={'label':'Valid','reason':'Understandable report','revision':0})
    assert r.status_code==200,r.text
    assert c.post(f'/api/complaints/{cid}/action',json={'action':'clarify','reason':'Which landmark?','revision':1}).status_code==200
    login(c)
    assert c.post(f'/api/complaints/{cid}/respond',json={'description':'The fictional court streetlight is broken at Purok 2. Please repair it.','location':'Purok 2','ongoing':'Yes','revision':2}).status_code==200
    data=c.get(f'/api/complaints/{cid}').json()
    assert len(data['versions'])==2 and data['versions'][0]['description']==initial['versions'][0]['description']
    assert data['complaint']['disposition']=='Under review'
    login(c,True)
    assert len(c.get(f'/api/complaints/{cid}').json()['reviews'])==1
    assert c.post(f'/api/complaints/{cid}/action',json={'action':'accept','revision':3}).status_code==409
    assert c.post(f'/api/complaints/{cid}/review',json={'label':'Valid','reason':'New version reviewed','revision':3}).status_code==200
    assert c.post(f'/api/complaints/{cid}/action',json={'action':'accept','revision':4}).status_code==200
    assert c.post(f'/api/complaints/{cid}/action',json={'action':'resolved','reason':'Skip','revision':5}).status_code==409
    assert c.post(f'/api/complaints/{cid}/action',json={'action':'ongoing','reason':'Work started','revision':5}).status_code==200
    assert c.post(f'/api/complaints/{cid}/action',json={'action':'resolved','reason':'Repaired in fictional test','revision':6}).status_code==200
    assert c.get(f'/api/complaints/{cid}').json()['complaint']['case_status']=='Resolved'
    with main.connect() as db:
        with pytest.raises(Exception):db.execute('DELETE FROM versions')

def test_authorization_and_csrf(setup):
    c=setup
    assert c.get('/api/complaints').status_code==401
    login(c);cid=submit(c)
    assert c.get('/api/models').status_code==403
    login(c,name='another')
    assert c.get(f'/api/complaints/{cid}').status_code==404
    c.headers['X-CSRF-Token']='wrong'
    assert c.post('/api/complaints',json={'description':'Example','ongoing':'Yes'}).status_code==403
    assert c.post('/api/admin/login',json={'username':'another','password':PASSWORD}).status_code==401

def test_rejection_and_stale_updates(setup):
    c=setup;login(c);cid=submit(c);login(c,True)
    assert c.post(f'/api/complaints/{cid}/review',json={'label':'Spam','reason':'Synthetic correction','revision':0}).status_code==200
    assert c.post(f'/api/complaints/{cid}/action',json={'action':'reject','reason':'No report intent','revision':0}).status_code==409
    assert c.post(f'/api/complaints/{cid}/action',json={'action':'reject','reason':'No report intent','revision':1}).status_code==200
    assert c.get(f'/api/complaints/{cid}').json()['complaint']['case_status'] is None

def test_training_duplicate_checks_and_approval(setup):
    c=setup;login(c);cid=submit(c);login(c,True)
    assert c.post(f'/api/complaints/{cid}/review',json={'label':'Valid','reason':'Clear','permitted':True,'revision':0}).status_code==200
    data=c.get('/api/models').json()
    assert len(data['feedback'])==1
    assert c.post('/api/models/train',json={'review_ids':[99999],'acknowledge':True}).status_code==409
    assert c.post('/api/models/1/activate',json={'acknowledge':False}).status_code==422
    assert c.post('/api/models/1/activate',json={'acknowledge':True}).status_code==409
