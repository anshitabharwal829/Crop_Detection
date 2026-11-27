import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import ml  # noqa: E402
import storage  # noqa: E402


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("CROP_DB", str(tmp_path / "test.db"))


def test_accounts():
    assert storage.create_user("farmer", "short")
    assert storage.create_user("bad name", "long-enough-pw")
    assert storage.create_user("farmer", "long-enough-pw") is None
    assert storage.create_user("FARMER", "long-enough-pw") == "Username already exists."
    assert storage.authenticate("Farmer", "long-enough-pw") == "farmer"
    assert storage.authenticate("farmer", "wrong-password") is None


def test_history_is_per_user():
    storage.add_history("a", "crop", {"N": 1}, "rice", 0.9)
    assert storage.get_history("b") == []
    assert storage.get_history("a")[0]["Result"] == "rice"
    storage.clear_history("a")
    assert storage.get_history("a") == []


def test_data_is_clean_and_every_class_predictable():
    assert ml.load_data("crop")["label"].nunique() == 22
    names = set(ml.load_data("fertilizer")["Fertilizer Name"])
    assert "10-26-26" in names and "10/26/2026" not in names
    assert len(ml.load_model("crop")["classes"]) == 22


@pytest.mark.parametrize("task", ml.TASKS)
def test_models_fit_their_data(task):
    df = ml.load_data(task)
    result = ml.predict_batch(ml.load_model(task), df[ml.features(task)])
    assert (result["recommendation"] == df[ml.TASKS[task]["target"]]).mean() > 0.97


def test_batch_validation():
    ref = ml.load_data("fertilizer")
    good = ref[ml.features("fertilizer")].head(3).copy()
    good["Soil Type"] = good["Soil Type"].str.upper()
    assert ml.validate_batch("fertilizer", good, ref)["Soil Type"].iloc[0] == ref["Soil Type"].iloc[0]
    for bad in (good.drop(columns="Moisture"), good.assign(Moisture="x"),
                good.assign(Moisture=float("inf")), good.assign(**{"Soil Type": "Mud"}),
                good.head(0), pd.concat([good] * 2000)):
        with pytest.raises(ValueError):
            ml.validate_batch("fertilizer", bad, ref)


def test_dosage():
    product, supplied, shortfall = ml.dosage((18, 46, 0), (60, 46, 20), 2)
    assert product == pytest.approx(200)
    assert supplied == pytest.approx([36, 92, 0])
    assert shortfall == pytest.approx([84, 0, 40])
    assert ml.dosage((46, 0, 0), (0, 40, 0), 1) is None


def test_ui_every_page():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    app.text_input(key="new_user").input("tester")
    app.text_input(key="new_pass").input("password-123")
    app.text_input(key="confirm_pass").input("password-123")
    next(b for b in app.button if b.label == "Create account").click().run()
    assert app.success
    app.text_input(key="login_user").input("tester")
    app.text_input(key="login_pass").input("password-123")
    next(b for b in app.button if b.label == "Login").click().run()
    assert app.session_state.user == "tester"

    for page, button in (("Crop Recommendation", "Recommend Crop"),
                         ("Fertilizer Recommendation", "Recommend Fertilizer")):
        app.sidebar.radio[0].set_value(page).run()
        next(b for b in app.button if b.label == button).click().run()
        assert app.success and not app.exception

    for page in ("Dosage Calculator", "Batch Prediction", "My History", "Models & Data"):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
    assert len(storage.get_history("tester")) == 2

    next(b for b in app.sidebar.button if b.label == "Logout").click().run()
    assert "user" not in app.session_state
