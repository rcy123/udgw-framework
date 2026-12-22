import json

from udgw.cli import main


def test_cli_split_and_doctor(tmp_path, config_factory, capsys):
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(config_factory()), encoding="utf-8")
    assert main(["split", "--config", str(cfg_path)]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert "train_ids" in payload and "test_ids" in payload and payload["hash"]

    assert main(["doctor", "--config", str(cfg_path)]) == 0
    doctor = json.loads(capsys.readouterr().out)
    assert "unet" in doctor["models_registered"]
    assert doctor["n_official_test"] == 2


def test_cli_stats_from_per_image_csv(tmp_path, capsys):
    cols = "image_id,role,f1,cl_dice\n"
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text(cols + "img0,exploratory,0.80,0.79\nimg1,exploratory,0.82,0.81\n", encoding="utf-8")
    b.write_text(cols + "img0,exploratory,0.79,0.77\nimg1,exploratory,0.81,0.80\n", encoding="utf-8")
    out_json = tmp_path / "stats.json"
    code = main(["stats", "--csv", f"new={a}", f"old={b}", "--reference", "old",
                 "--metrics", "f1,cl_dice", "--n-boot", "200", "--out", str(out_json)])
    assert code == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["reference"] == "old"
    comp = payload["metrics"]["f1"]["comparisons"]["new"]
    assert comp["n_shared_images"] == 2
    assert comp["mean_diff"] > 0


def test_cli_reports_errors_with_nonzero_exit(tmp_path, capsys):
    assert main(["split", "--config", str(tmp_path / "missing.json")]) == 1
    assert "error:" in capsys.readouterr().err
