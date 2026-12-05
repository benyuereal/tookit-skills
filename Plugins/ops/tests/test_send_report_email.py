#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""进展邮件发送器：缺配置/ dry-run 时落盘不报错；有配置则走 SMTP(SSL)。"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "send_report_email.py"


def _load():
    spec = importlib.util.spec_from_file_location("_send_mail_test", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


M = _load()


def test_missing_config_saves_report(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setattr(M, "OUT_DIR", tmp_path / "reports")
    ok, why = M.send("测试", "正文")
    assert not ok and "缺少配置" in why, why
    assert list((tmp_path / "reports").glob("*.md")), "应落盘报告"


def test_dry_run_ok(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "OUT_DIR", tmp_path / "reports")
    rc = M.main(["--dry-run", "--subject", "dry", "--body", "x"])
    assert rc == 0
    assert list((tmp_path / "reports").glob("*.md"))


def test_config_parsed(tmp_path, monkeypatch):
    env = tmp_path / "mail.env"
    env.write_text("MAIL_USER=a@b.c\nMAIL_PASS=secret\nMAIL_TO=x@y.z\n", encoding="utf-8")
    monkeypatch.setattr(M, "ENV_FILE", env)
    conf = M._load_conf()
    assert conf["MAIL_USER"] == "a@b.c" and conf["MAIL_TO"] == "x@y.z"
