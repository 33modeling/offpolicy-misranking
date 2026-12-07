"""Observed scheduling reasons and current-process progress; no GPU/model work."""
import importlib
import json
from pathlib import Path
import time

import pytest


@pytest.fixture
def supervisor(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('v8_supervisor')


def test_completed_task_progress_is_not_reported_as_work_of_an_idle_launch(tmp_path,supervisor):
    (tmp_path/'rank-0.json').write_text(json.dumps(dict(stage='generation',updated=time.time())))
    control=dict(kind=None,state='S',env={'V8_LAUNCH_ID':'L','SRGC_PROGRESS_DIR':str(tmp_path)})
    assert supervisor.work_events({42:control},'L',tmp_path)==[]


def test_resumed_child_does_not_inherit_previous_attempt_progress(tmp_path,supervisor):
    started=time.time()
    (tmp_path/'rank-0.json').write_text(json.dumps(dict(stage='policy_update',updated=started-600)))
    child=dict(kind='task',state='S',started_at=started,env={'V8_LAUNCH_ID':'L','SRGC_PROGRESS_DIR':str(tmp_path)})
    assert supervisor.work_events({42:child},'L',tmp_path)==[]


def test_old_work_record_is_no_progress_even_while_process_is_alive(tmp_path,supervisor):
    now=time.time()
    event=dict(stage='generation',updated=now-300,progress_kind='returned_decode_steps',response_tokens=12)
    (tmp_path/'rank-0.json').write_text(json.dumps(event))
    child=dict(kind='task',state='S',started_at=now-600,env={'V8_LAUNCH_ID':'L','SRGC_PROGRESS_DIR':str(tmp_path)})
    text=' '.join(supervisor.work_events({42:child},'L',tmp_path))
    assert 'state=NO_PROGRESS' in text and 'last new token' in text and '300s ago' in text
    assert '12 tokens' in text
    event['updated']=time.time();(tmp_path/'rank-0.json').write_text(json.dumps(event))
    assert 'state=RUNNING' in ' '.join(supervisor.work_events({42:child},'L',tmp_path))
