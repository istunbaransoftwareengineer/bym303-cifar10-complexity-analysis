import json

from build_site import ORDER, build


def test_site_data_is_complete(tmp_path):
    out = tmp_path / "data.js"
    data = build(out)
    text = out.read_text(encoding="utf-8")
    assert text.splitlines()[1].startswith("window.STUDY = ")
    parsed = json.loads(text.split("window.STUDY = ", 1)[1].rstrip().rstrip(";"))
    assert parsed == json.loads(json.dumps(data))
    assert [m["name"] for m in data["models"]] == ORDER
    # every model has all four data sizes and the key metrics
    for m in ORDER:
        rows = [r for r in data["main"] if r["model"] == m]
        assert sorted(r["n"] for r in rows) == [5000, 12500, 25000, 50000]
        assert all(r["accuracy"] and r["train_time_s"] and r["vram_mb"] for r in rows)
    assert data["meta"]["runs"] == 100
    for key in ("batch", "batch_fit", "curves", "energy_to_accuracy", "cpu"):
        assert data[key], key
