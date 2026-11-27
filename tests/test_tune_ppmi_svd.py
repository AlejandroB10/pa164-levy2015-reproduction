import csv

import pytest

import tune_ppmi_svd

ROWS = [
    dict(method="ppmi", dim="", cds="1.0", neg="1", eig="", **{"w+c": "False"}, mrr="0.05"),
    dict(method="ppmi", dim="", cds="0.75", neg="1", eig="", **{"w+c": "False"}, mrr="0.07"),
    dict(method="svd", dim="300", cds="1.0", neg="5", eig="0.5", **{"w+c": "True"}, mrr="0.09"),
    dict(method="svd", dim="100", cds="1.0", neg="1", eig="0.0", **{"w+c": "False"}, mrr="0.06"),
]


def test_val_best_is_chosen_per_method(tmp_path, monkeypatch):
    monkeypatch.setattr(tune_ppmi_svd, "RESULTS", tmp_path)
    with open(tmp_path / "ppmi_svd_val.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, ROWS[0].keys())
        writer.writeheader()
        writer.writerows(ROWS)
    best = tune_ppmi_svd.best_val_configs()
    assert best["ppmi"]["cds"] == 0.75 and best["ppmi"]["dim"] == ""
    assert (best["svd"]["dim"], best["svd"]["neg"], best["svd"]["eig"], best["svd"]["w_plus_c"]) == (300, 5, 0.5, True)


def test_test_split_is_reported_once(tmp_path, monkeypatch):
    monkeypatch.setattr(tune_ppmi_svd, "RESULTS", tmp_path)
    (tmp_path / "ppmi_svd_test.csv").write_text("model\n")
    with pytest.raises(SystemExit, match="reported once"):
        tune_ppmi_svd.test(force=False)


def test_vanilla_svd_dim_is_in_the_grid():
    # build() truncates the grid's SVD, so the vanilla dim has to be one of the grid dims.
    assert tune_ppmi_svd.vanilla_configs()["svd"]["dim"] in tune_ppmi_svd.GRID["dim"]
