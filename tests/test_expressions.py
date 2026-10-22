import numpy as np
import pandas as pd
import pytest
from pipeline.expressions import apply_program, validate_program


def test_expression_features_are_finite_and_keep_index():
    X = pd.DataFrame({'x':[1,4,np.inf], 'z':[0,2,0]}, index=[3,8,12])
    out = apply_program(X, [{'name':'feat_ratio','expression':'sqrt(abs(col("x"))) / col("z")'}])
    assert list(out.index) == [3,8,12]
    assert np.isfinite(out.to_numpy()).all()
    assert out.iloc[1,0] == 1


@pytest.mark.parametrize('expression', ['__import__("os").system("id")', 'col("x").values',
    '[x for x in col("x")]', 'col("target")', 'col("x")[0]', '2 ** 100000',
    '(lambda: 1)()', 'open("/tmp/evil")', 'col("x", "x")'])
def test_untrusted_code_is_rejected(expression):
    with pytest.raises(ValueError):
        validate_program([{'name':'feat_bad','expression':expression}], ['x'])


def test_program_size_and_names_are_limited():
    with pytest.raises(ValueError):
        validate_program([{'name':'feat_x','expression':'1'}]*9)
    with pytest.raises(ValueError):
        validate_program([{'name':'x','expression':'1'}])


def test_scalar_division_by_zero_uses_same_finite_policy_as_arrays():
    result = apply_program(pd.DataFrame({'x':[1,2]}), [{'name':'feat_constant', 'expression':'1 / 0'}])
    assert result['feat_constant'].tolist() == [0.0, 0.0]
