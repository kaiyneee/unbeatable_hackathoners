from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.data import discover, write_submission, write_trivial_submission


def make_task(tmp_path, classification=False):
    train = pd.DataFrame({'id': range(8), 'x': range(8), 'target': ['a','b']*4 if classification else [float(x) for x in range(8)]})
    test = pd.DataFrame({'id': [30, 20, 10], 'x': [1,2,3]})
    train.to_csv(tmp_path/'train.csv', index=False)
    test.to_csv(tmp_path/'test.csv', index=False)
    pd.DataFrame({'id':[10,30,20], 'target':['a']*3 if classification else [0.]*3}).to_csv(tmp_path/'sample_submission.csv',index=False)
    (tmp_path/'task.md').write_text('Основная метрика: Macro F1' if classification else 'Метрика: RMSE')
    return discover(tmp_path/'task.md')


def test_submission_uses_test_order_and_template_columns(tmp_path):
    task = make_task(tmp_path)
    write_submission([1.,2.,3.], task)
    output = pd.read_csv(task.output_path)
    assert output.id.tolist() == [30,20,10]
    assert output.target.tolist() == [1,2,3]
    assert list(output) == ['id','target']


@pytest.mark.parametrize('invalid', [[1], [1,np.inf,3], [1,np.nan,3], [[1],[2],[3]]])
def test_bad_prediction_preserves_checkpoint(tmp_path, invalid):
    task = make_task(tmp_path)
    write_trivial_submission(task)
    before = task.output_path.read_bytes()
    with pytest.raises((ValueError, TypeError)):
        write_submission(invalid, task)
    assert task.output_path.read_bytes() == before


def test_rejects_unknown_class(tmp_path):
    task = make_task(tmp_path, True)
    with pytest.raises(ValueError, match='неизвестный'):
        write_submission(['a','b','evil'], task)


def test_duplicate_id_is_not_silently_expanded(tmp_path):
    make_task(tmp_path)
    pd.DataFrame({'id':[10,10,30], 'x':[1,2,3]}).to_csv(tmp_path/'test.csv',index=False)
    with pytest.raises(ValueError, match='уникальными'):
        discover(tmp_path)


def test_does_not_overwrite_inputs(tmp_path, monkeypatch):
    make_task(tmp_path)
    original = (tmp_path/'train.csv').read_bytes()
    monkeypatch.setenv('SUBMISSION_PATH', str(tmp_path/'train.csv'))
    with pytest.raises(ValueError, match='перезапись'):
        discover(tmp_path)
    assert (tmp_path/'train.csv').read_bytes() == original


def test_directory_entry_reads_metric_from_markdown(tmp_path):
    make_task(tmp_path)
    (tmp_path/'task.md').write_text('Основная метрика: MAE')
    assert discover(tmp_path).eval_metric == 'mae'


def test_id_mismatch_rejected(tmp_path):
    make_task(tmp_path)
    pd.DataFrame({'id':[10,20,999],'target':[0,0,0]}).to_csv(tmp_path/'sample_submission.csv',index=False)
    with pytest.raises(ValueError, match='не совпадают'):
        discover(tmp_path)
