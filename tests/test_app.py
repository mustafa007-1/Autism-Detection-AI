import joblib
import pytest
from streamlit.testing.v1 import AppTest

from asd import aq10, config
from asd.data import FEATURES, TARGET, load_dataset
from asd.model import AgeGroupEnsemble

APP = str(config.ROOT / "app.py")


@pytest.fixture(scope="module")
def trained():
    df = load_dataset(config.DATA_PATH)
    return AgeGroupEnsemble(random_state=0).fit(df[FEATURES], df[TARGET])


@pytest.fixture
def model_path(trained, tmp_path):
    import sklearn
    model = trained
    metrics = {"sklearn_version": sklearn.__version__, "n_test": 1,
               "test": {"accuracy": 1.0, "roc_auc": 1.0}}
    path = tmp_path / "asd_model.joblib"
    joblib.dump({"model": model, "test_index": [], "metrics": metrics}, path)
    return path


@pytest.fixture
def app(model_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_PATH", model_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return at


def result_text(at) -> str:
    return " ".join(e.value for e in [*at.warning, *at.info, *at.error])


def answer(at, group, autistic: bool, skip: int | None = None, trait_answers: int = 10):
    """Answer every item on the autistic-trait side (or the other side); with `trait_answers`,
    only the first that many items are on the trait side."""
    for i, item in enumerate(aq10.QUESTIONNAIRES[group], start=1):
        if i == skip:
            continue
        on_agree_side = item.agree_scores == (autistic and i <= trait_answers)
        at.radio(key=f"{group}_q{i}").set_value("Definitely agree" if on_agree_side else "Definitely disagree")
    at.selectbox(key="gender").set_value("Male")
    at.selectbox(key="ethnicity").set_value("White-European")


def submit(at):
    at.button[0].click().run()
    assert not at.exception
    return at


def test_adult_high_score(app):
    answer(app, aq10.ADULT, autistic=True)
    submit(app)
    assert app.metric[0].value == "10 / 10"
    assert "At or above the referral cutoff" in app.warning[0].value


def test_adult_low_score(app):
    answer(app, aq10.ADULT, autistic=False)
    submit(app)
    assert app.metric[0].value == "0 / 10"
    assert "Below the referral cutoff" in result_text(app)
    assert "does not rule autism out" in result_text(app)
    assert not app.warning and not app.error


@pytest.mark.parametrize("age, group", [(25, aq10.ADULT), (14, aq10.ADOLESCENT)])
@pytest.mark.parametrize("score, refer", [(5, False), (6, True), (7, True)])
def test_the_cutoff_is_six_or_above(app, age, group, score, refer):
    """NICE CG142 (amended June 2021): offer an assessment at 6 or above, not above 6."""
    app.number_input[0].set_value(age).run()
    answer(app, group, autistic=True, trait_answers=score)
    submit(app)
    assert app.metric[0].value == f"{score} / 10"
    assert bool(app.warning) == refer
    assert "disagree" not in result_text(app), "the model and the cutoff should agree"


def test_extreme_estimates_are_not_shown_as_certain(app):
    answer(app, aq10.ADULT, autistic=False)
    submit(app)
    assert app.metric[1].value not in ("0%", "100%")


def test_ethnicity_can_be_withheld(app):
    answer(app, aq10.ADULT, autistic=True)
    app.selectbox(key="ethnicity").set_value("Prefer not to say")
    submit(app)
    assert app.metric[0].value == "10 / 10"


def test_a_retrained_model_is_picked_up_without_a_restart(app, model_path):
    bundle = joblib.load(model_path)
    bundle["metrics"]["n_test"] = 4321
    joblib.dump(bundle, model_path)
    app.run()
    assert "4321" in app.expander[0].markdown[0].value


def test_adolescent_uses_adolescent_questionnaire(app):
    app.number_input[0].set_value(14).run()
    assert aq10.QUESTIONNAIRES[aq10.ADOLESCENT][0].text in app.radio(key="Adolescent_q1").label
    answer(app, aq10.ADOLESCENT, autistic=True)
    submit(app)
    assert app.metric[0].value == "10 / 10"
    assert "At or above the referral cutoff" in app.warning[0].value


def test_unanswered_questions_are_reported(app):
    submit(app)
    message = app.error[0].value
    assert "Please answer everything" in message
    assert all(f"question {i}" in message for i in range(1, 11))
    assert "gender" in message and "ethnicity" in message
    assert not app.metric


def test_partially_answered_form_lists_only_missing_items(app):
    answer(app, aq10.ADULT, autistic=True, skip=3)
    submit(app)
    message = app.error[0].value
    assert "question 3" in message and "question 1," not in message
    assert not app.metric


def test_about_section_always_renders(app):
    assert app.expander
    submit(app)
    assert app.expander
