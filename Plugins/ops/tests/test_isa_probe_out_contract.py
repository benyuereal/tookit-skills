# -*- coding: utf-8 -*-
"""`isa_probe.py --out` 的契约：**给了就必须写文件**（与 rc 无关）。

## 为什么单独锁这一条（2026-12-03 实测缺陷）

`nextstep.plan_next` 的 isa 分支生成的命令是：

    python3 -I scripts/tools/isa_probe.py <产物> --kernel <符号> \
        --expect <指令> --out <卡>/runs/isa/isa_check.json --json

而 `isa_probe.py` 原来只在两处调 `write_json`：`--method` 分支、身份校验分支。
`--kernel + --expect` 这条路径落到 `show_symbol_check()`，**它没有 out 参数**，
于是 `--out` 被静默忽略：

    rc=0、JSON 打到了 stdout、但 runs/isa/ 里什么都没有

后果是链条上游的 `nextstep.isa_state()` 判「`runs/isa/` 里没有 *.json」→
永远 done=False → ISA 任务死循环（而且 rc=0 让人以为成功了）。

## 三条判据

  1. 成功路径（声称的指令出现了，rc=0）→ 文件必须存在且 `all_present=True`
  2. 失败路径（没找到，rc=1）→ **文件也必须存在**，`all_present=False`
     （否则「跑了没找到」与「根本没跑」无法区分，上游会把失败当没做）
  3. stdout 的 payload 要报出 `out`（人读输出能核对写到哪了）

前两条用真实的 `.co`（hipBLASLt 自带产物）跑，不 mock —— `--out` 是否落盘
是**进程边界**上的行为，mock 掉就等于没验证。
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ISA = REPO / "scripts" / "tools/isa_probe.py"

#: 真产物：本机 hipBLASLt 自带（没有就声明显式 skip，不假装跑过）。
_CO_CANDIDATES = (
    Path("/opt/dtk/lib/hipblaslt/library_bw_nmz/extop_gfx938.co"),
)

#: 这组符号/指令是从上面那个 .co 里实测出来的稳定组合（selftest 也用它）。
_SYM_HIT = "LayerNorm_DT_S_W_256_C_4_S_0"
_EXPECT_HIT = "s_waitcnt"      # 该符号块里真的出现
_EXPECT_MISS = "ds_read"       # 该符号块里不出现（用来验失败路径）


def _co():
    for p in _CO_CANDIDATES:
        if p.is_file():
            return p
    return None


@pytest.fixture(scope="module")
def co():
    p = _co()
    if p is None:
        pytest.skip("本机没有 hipBLASLt 的 .co 产物（声明式 skip，不静默通过）")
    return p


def _run(co, expect, out):
    return subprocess.run(
        [sys.executable, "-I", str(ISA), str(co), "--kernel", _SYM_HIT,
         "--expect", expect, "--out", str(out), "--json"],
        capture_output=True, text=True, timeout=300)


def test_out_written_on_success_path(tmp_path, co):
    """rc=0 时 --out 必须落盘（防「静默丢数据」）。"""
    out = tmp_path / "runs" / "isa" / "isa_check.json"
    p = _run(co, _EXPECT_HIT, out)
    assert p.returncode == 0, (p.returncode, p.stdout[-400:], p.stderr[-400:])
    assert out.is_file(), (
        "--out 给了但没落盘 —— rc=0 的静默丢数据（上游 isa_state 会永远 done=False）")
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["kernel"] == _SYM_HIT, d
    assert d["all_present"] is True, d


def test_out_written_on_failure_path(tmp_path, co):
    """rc=1（声称的指令没出现）时也必须留文件。

    「跑了、没找到」是**有效结论**；只有留下文件，`isa_state` 才能区分布
    「证据说没有」和「根本没跑」。把失败当没跑，agent 会重跑同一个命令到死。
    """
    out = tmp_path / "runs" / "isa" / "miss.json"
    p = _run(co, _EXPECT_MISS, out)
    assert p.returncode == 1, (p.returncode, p.stdout[-400:])
    assert out.is_file(), "rc=1 时 --out 没落盘：跑失败被当成没跑"
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["all_present"] is False and d["missing"], d


def test_out_json_payload_reports_where(tmp_path, co):
    """stdout 的 payload 带上 `out` 路径（人读输出可核对）。"""
    out = tmp_path / "a.json"
    p = _run(co, _EXPECT_HIT, out)
    doc = json.loads(p.stdout)
    assert doc.get("out") == str(out), doc.get("out")
    # 文件里**不**自引用（避免写出一个指向自己的字段）
    assert "out" not in json.loads(out.read_text(encoding="utf-8"))


def test_out_parent_dir_is_created(tmp_path, co):
    """`--out` 的父目录不存在时必须自己建（cmd 里没有 mkdir -p）。"""
    out = tmp_path / "deep" / "nest" / "isa.json"
    assert not out.parent.exists()
    p = _run(co, _EXPECT_HIT, out)
    assert p.returncode == 0, (p.returncode, p.stdout[-400:])
    assert out.is_file(), "--out 的父目录没被自动创建"


def test_tag_makes_evidence_claimable(tmp_path, co):
    """`--tag` 让落盘物能被 `escalation.load_isa_evidence` 按候选认领。

    断链（2026-12-04，真实复现）：`--expect ds_read --out ...` 落盘的 JSON 只有
    `claims`，没有 `tag`；而 `load_isa_evidence` 按 `tag` 建 key、按
    `patterns`/`counts` 读计数 → 证据落到空 key 且 patterns={}，
    E5「SASS 未验证」**永远**成立（证据写了却没人能认领，isa 死循环）。

    判据：带 `--tag <候选>` 时，落盘物必须让消费方能按该 tag 读到非空计数。
    """
    out = tmp_path / "runs" / "isa" / "isa_check.json"
    cmd = [sys.executable, "-I", str(ISA), str(co), "--kernel", _SYM_HIT,
           "--expect", _EXPECT_HIT, "--tag", "p2-barrier-width",
           "--out", str(out), "--json"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, (p.returncode, p.stdout[-400:], p.stderr[-400:])

    sys.path.insert(0, str(REPO / "Plugins/ops/engine"))
    import escalation as E
    ev = E.load_isa_evidence(tmp_path)
    assert "p2-barrier-width" in ev, (
        "落盘物没有被 tag 认领 —— E5 会永远判未验证：%r" % (ev,))
    assert ev["p2-barrier-width"]["patterns"], (
        "认领到了 tag 但计数为空（claims 没映射成 counts）：%r"
        % (ev["p2-barrier-width"],))
