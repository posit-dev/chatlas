from chatlas import Model


def test_model_defaults():
    m = Model(name="gpt-x")
    assert m.name == "gpt-x"
    assert m.params == {}
    assert m.extra_args == {}


def test_model_defaults_not_shared():
    a = Model(name="a")
    b = Model(name="b")
    assert a.params is not b.params
    assert a.extra_args is not b.extra_args
