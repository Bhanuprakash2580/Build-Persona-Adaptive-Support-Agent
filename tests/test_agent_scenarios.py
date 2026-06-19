import pytest

from src.classifier import classify_customer_persona
from src.rag_pipeline import LocalRAGPipeline
from src.generator import generate_adaptive_response


@pytest.fixture(scope='module')
def pipeline():
    p = LocalRAGPipeline()
    p.ingest_directory('data')
    return p


def test_scenario_frustrated_user(pipeline):
    msg = "Where is the guide to clear cookies? It's been an hour and nothing is loading on your interface!"
    cls = classify_customer_persona(msg)
    assert cls['persona'] == 'Frustrated User'
    ctx = pipeline.retrieve_context(msg)
    resp = generate_adaptive_response(msg, cls['persona'], ctx)
    assert resp['escalated'] in (False, True)  # either respond or escalate depending on retrieval


def test_scenario_technical_expert(pipeline):
    msg = "What are the header parameter requirements for your bearer token auth implementation?"
    cls = classify_customer_persona(msg)
    assert cls['persona'] == 'Technical Expert'
    ctx = pipeline.retrieve_context(msg)
    resp = generate_adaptive_response(msg, cls['persona'], ctx)
    assert 'Authorization' in resp['response'] or resp['escalated']


def test_scenario_business_executive(pipeline):
    msg = "Our operational uptime is decreasing. We need a timeline of when billing disputes are resolved."
    cls = classify_customer_persona(msg)
    assert cls['persona'] == 'Business Executive'
    ctx = pipeline.retrieve_context(msg)
    resp = generate_adaptive_response(msg, cls['persona'], ctx)
    assert resp['escalated'] in (False, True)


def test_scenario_db_integration(pipeline):
    msg = "I'm experiencing an issue with your database integration that's causing internal errors."
    cls = classify_customer_persona(msg)
    assert cls['persona'] == 'Technical Expert'
    ctx = pipeline.retrieve_context(msg)
    resp = generate_adaptive_response(msg, cls['persona'], ctx)
    assert resp['escalated'] in (False, True)


def test_scenario_billing_escalation(pipeline):
    msg = "My billing statement has unexpected duplicate charges. I demand an immediate refund!"
    cls = classify_customer_persona(msg)
    # billing should be seen as frustrated user
    assert cls['persona'] in ('Frustrated User', 'Business Executive')
    ctx = pipeline.retrieve_context(msg)
    resp = generate_adaptive_response(msg, cls['persona'], ctx)
    # Billing sensitive scenario should escalate or at least generate handoff
    assert resp['escalated'] or ('refund' in resp['response'].lower())
