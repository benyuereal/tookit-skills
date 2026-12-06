#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""send_report_email —— 把进展报告发到指定邮箱（默认 benglobal@163.com）。

配置放 `/workspace/mail.env`（不要贴进对话；容器本地文件）：
    MAIL_HOST=smtp.163.com
    MAIL_PORT=465
    MAIL_SSL=1
    MAIL_USER=benglobal@163.com
    MAIL_PASS=<163 客户端授权码，不是登录密码>
    MAIL_TO=benglobal@163.com

用法：
    python3 -I scripts/send_report_email.py --subject "moE 进展 14:40" --body-file /tmp/report.md
    python3 -I scripts/send_report_email.py --dry-run ...   # 只落盘不发信

没有配置 / dry-run：把报告写到 `/workspace/claude-session/reports/<ts>.md` 并打印路径，
退出码 0（不算失败，方便定时任务继续跑）。
"""
import argparse
import datetime as _dt
import os
import smtplib
import ssl
import sys
from email.header import Header
from email.mime.text import MIMEText
from pathlib import Path

ENV_FILE = Path(os.environ.get("OPB_MAIL_ENV") or "/workspace/mail.env")
OUT_DIR = Path("/workspace/claude-session/reports")


def _load_conf():
    conf = {}
    if ENV_FILE.is_file():
        for ln in ENV_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, v = ln.split("=", 1)
            conf[k.strip()] = v.strip().strip('"').strip("'")
    conf.setdefault("MAIL_HOST", "smtp.163.com")
    conf.setdefault("MAIL_PORT", "465")
    conf.setdefault("MAIL_SSL", "1")
    conf.setdefault("MAIL_TO", "benglobal@163.com")
    return conf


def save_report(subject: str, body: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    p = OUT_DIR / ("%s_%s.md" % (ts, "".join(
        ch if ch.isalnum() or ch in "-_" else "_" for ch in subject)[:40]))
    p.write_text("# %s\n\n%s\n" % (subject, body), encoding="utf-8")
    return p


def send(subject: str, body: str) -> tuple:
    conf = _load_conf()
    need = ("MAIL_USER", "MAIL_PASS")
    missing = [k for k in need if not conf.get(k)]
    if missing:
        p = save_report(subject, body)
        return False, "缺少配置 %s（写入 %s）" % (missing, p)
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = Header(subject, "utf-8")
    msg["From"] = conf["MAIL_USER"]
    msg["To"] = conf["MAIL_TO"]
    host, port = conf["MAIL_HOST"], int(conf["MAIL_PORT"])
    if str(conf.get("MAIL_SSL", "1")) in ("1", "true", "yes"):
        ctx = ssl.create_default_context()
        srv = smtplib.SMTP_SSL(host, port, timeout=20, context=ctx)
    else:
        srv = smtplib.SMTP(host, port, timeout=20)
        srv.starttls(context=ssl.create_default_context())
    try:
        srv.login(conf["MAIL_USER"], conf["MAIL_PASS"])
        srv.sendmail(conf["MAIL_USER"], [conf["MAIL_TO"]], msg.as_string())
    finally:
        try:
            srv.quit()
        except Exception:                                # noqa: BLE001
            pass
    return True, "已发送到 %s" % conf["MAIL_TO"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="MoE 优化进展")
    ap.add_argument("--body-file", default="")
    ap.add_argument("--body", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    body = a.body
    if a.body_file:
        body = Path(a.body_file).read_text(encoding="utf-8", errors="replace")
    if not body:
        body = sys.stdin.read()
    if a.dry_run:
        p = save_report(a.subject, body)
        print("dry-run：报告已落盘 %s" % p)
        return 0
    ok, why = send(a.subject, body)
    print(("ok: " if ok else "warn: ") + why)
    return 0


if __name__ == "__main__":
    sys.exit(main())
