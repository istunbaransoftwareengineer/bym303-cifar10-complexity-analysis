import argparse

import pytest

from config import parse_with_config


def make_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    return ap


def test_yaml_sets_defaults_and_cli_overrides(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("epochs: 3\nseeds: [1, 2]\n")
    cfg = parse_with_config(make_parser(), ["--config", str(f)])
    assert cfg.epochs == 3 and cfg.seeds == [1, 2]
    cfg = parse_with_config(make_parser(), ["--config", str(f), "--epochs", "7"])
    assert cfg.epochs == 7


def test_unknown_key_is_rejected(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("epochz: 3\n")
    with pytest.raises(SystemExit):
        parse_with_config(make_parser(), ["--config", str(f)])
