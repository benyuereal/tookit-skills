#!/usr/bin/env bash
# -*- coding: utf-8 -*-
# scripts/run_unit_container.sh —— 容器内一键测试（单元测试 / E2E）的**唯一入口**。
#
# 为什么要这个脚本（而不是让人记 pytest 命令）
# ------------------------------------------------------------------
# 1. 测试必须在**容器里**跑：宿主 node3 上没有 DTK/PyYAML/仓库依赖，直接 pytest
#    会收集失败或跑出假绿。所以默认从宿主 `docker exec` 进容器（容器里再跑本脚本）。
# 2. 单元测试与 E2E 的**顺序固定**：单元先、E2E 最后（E2E 慢且要占真卡的用例在
#    gpu marker 后面）。`docs/operations/TESTING.md` 是配套文档。
# 3. 输出机器可读的 collected/passed/failed/skipped/耗时，失败退出码非 0 ——
#    不给「看起来跑完了」留空间。
#
# 用法
# ----
#   scripts/run_unit_container.sh                 # = --full（全量单元，默认）
#   scripts/run_unit_container.sh --fast          # 快速道 -m "not slow and not env"
#   scripts/run_unit_container.sh --paths Plugins/ops/tests/test_loop.py
#   scripts/run_unit_container.sh --paths Plugins/ops/tests Plugins/ops/hooks
#   scripts/run_unit_container.sh --e2e           # E2E（-m "not gpu"）
#   scripts/run_unit_container.sh --e2e --gpu     # 显式含 GPU 用例（仅在干净窗口）
#
# 选项
# ----
#   --fast          快速道：-m "not slow and not env"
#   --full          全量单元（默认）
#   --paths A [B..] 指定 pytest 路径（覆盖默认单元路径；不再自动排除 tests/e2e）
#   --e2e           只跑 tests/e2e（单元跑完后才跑）
#   --gpu           允许 gpu marker 用例（默认 -m "not gpu"；真臂窗口才加）
#   --no-collect    跳过 `--collect-only`（省一次收集，collected 数改从 junit 推）
#   --out DIR       指定产物目录（默认 /tmp/c4-test-artifacts/<mode>-<时间戳>）
#   --dry-run       只打印将要执行的环境与命令，不跑
#   --repo DIR      容器内仓库路径（默认 /workspace/c4；脚本在仓库里时自动取仓库根）
#   --container C   容器名（默认 qwen38-yuebin-dflash2）
#   --host USER@HOST 经 ssh → docker exec（默认 OPS_SSH_HOST，未设且本机无 docker 时用 root@10.20.100.15）
#   --inside        内部开关：已在容器里，直接跑（由转发逻辑自动加）
#   -h, --help      显示本帮助
#
# 退出码
# ------
#   0 全绿；1 有失败；2 参数/收集/环境错误；其余透传 pytest 退出码。
#
# 环境变量
# --------
#   OPS_REPO / OPS_CONTAINER / OPS_SSH_HOST / OPS_TEST_ARTIFACTS
set -u -o pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONTAINER="${OPS_CONTAINER:-qwen38-yuebin-dflash2}"
HOST="${OPS_SSH_HOST:-}"
INSIDE=0
E2E=0
GPU=0
MODE="full"            # full | fast
NO_COLLECT=0
DRY=0
OUT_DIR=""
REPO=""
PATHS=()
HAVE_PATHS=0

usage() {
    sed -n '2,60p' "$0" | sed 's/^# \{0,1\}//'
}

die() { echo "✗ $*" >&2; exit 2; }

# ---- 参数解析 -------------------------------------------------------------
while [ $# -gt 0 ]; do
    case "$1" in
        --fast) MODE="fast"; shift ;;
        --full) MODE="full"; shift ;;
        --paths)
            HAVE_PATHS=1
            shift
            while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do
                # 也支持逗号分隔：--paths a,b
                _old_ifs="$IFS"; IFS=','
                for _p in $1; do PATHS+=("$_p"); done
                IFS="$_old_ifs"
                shift
            done
            [ "${#PATHS[@]}" -gt 0 ] || die "--paths 至少给一个路径"
            ;;
        --e2e) E2E=1; shift ;;
        --gpu) GPU=1; shift ;;
        --no-collect) NO_COLLECT=1; shift ;;
        --out) [ $# -ge 2 ] || die "--out 需要目录参数"; OUT_DIR="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --repo) [ $# -ge 2 ] || die "--repo 需要目录参数"; REPO="$2"; shift 2 ;;
        --container) [ $# -ge 2 ] || die "--container 需要参数"; CONTAINER="$2"; shift 2 ;;
        --host) [ $# -ge 2 ] || die "--host 需要参数"; HOST="$2"; shift 2 ;;
        --inside) INSIDE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "未知参数：$1（用 -h 看用法）" ;;
    esac
done

# ---- 决定在哪跑 -----------------------------------------------------------
# ① 已在容器内（或调用方显式声明）：本地跑。
# ② 宿主有 docker 且容器在跑：docker exec 进容器重跑本脚本。
# ③ 都没：经 ssh 到节点再 docker exec（本机只有 ssh 客户端时，如开发机）。
IN_CONTAINER=0
if [ "$INSIDE" = 1 ] || [ -f /.dockerenv ]; then
    IN_CONTAINER=1
fi

if [ "$IN_CONTAINER" = 0 ]; then
    [ -n "$REPO" ] || REPO="/workspace/c4"
    # 转发参数（内层 --repo 用容器内路径）
    FWD=(--inside --repo "$REPO" --container "$CONTAINER")
    [ "$MODE" = "fast" ] && FWD+=(--fast)
    [ "$E2E" = 1 ] && FWD+=(--e2e)
    [ "$GPU" = 1 ] && FWD+=(--gpu)
    [ "$NO_COLLECT" = 1 ] && FWD+=(--no-collect)
    [ -n "$OUT_DIR" ] && FWD+=(--out "$OUT_DIR")
    [ "$HAVE_PATHS" = 1 ] && FWD+=(--paths "${PATHS[@]}")
    if [ "$DRY" = 1 ]; then
        echo "[dry-run] 将在容器 ${CONTAINER} 里执行（仓库 ${REPO}）："
        echo "  bash scripts/run_unit_container.sh ${FWD[*]}"
        exit 0
    fi
    INNER='cd "$1" && shift && exec bash scripts/run_unit_container.sh "$@"'
    if command -v docker >/dev/null 2>&1 && docker inspect "$CONTAINER" >/dev/null 2>&1; then
        exec docker exec -i "$CONTAINER" bash -c "$INNER" _ "$REPO" "${FWD[@]}"
    fi
    command -v ssh >/dev/null 2>&1 || die "既不在容器内，也没有 docker/ssh 可用"
    [ -n "$HOST" ] || HOST="root@10.20.100.15"
    # ssh 会把参数拼成远端命令串 —— 必须自己 %q 转义（路径/参数里可能有空格）。
    REMOTE="docker exec -i $(printf '%q' "$CONTAINER") bash -c $(printf '%q' "$INNER") _ $(printf '%q' "$REPO")"
    for _a in "${FWD[@]}"; do REMOTE="$REMOTE $(printf '%q' "$_a")"; done
    echo "[ssh] $HOST → docker exec ${CONTAINER}（仓库 ${REPO}）"
    exec ssh -o ConnectTimeout=15 "$HOST" "$REMOTE"
fi

# ---- 容器内：确定仓库根 ---------------------------------------------------
if [ -z "$REPO" ]; then
    _guess="$(cd "$SCRIPT_DIR/.." && pwd)"
    if [ -f "$_guess/pytest.ini" ]; then
        REPO="$_guess"
    else
        REPO="/workspace/c4"
    fi
fi
[ -d "$REPO" ] || die "仓库目录不存在：$REPO"
[ -f "$REPO/pytest.ini" ] || die "$REPO 里没有 pytest.ini —— 不像本仓库根"
cd "$REPO" || die "cd $REPO 失败"

# ---- 组 pytest 参数 -------------------------------------------------------
BASE_PATHS=()
FILTER=()
IGNORE=()
if [ "$E2E" = 1 ]; then
    BASE_PATHS=(tests/e2e)
    if [ "$GPU" = 1 ]; then
        :                                   # 显式允许 gpu marker
    else
        FILTER=(-m "not gpu")               # 默认排除真卡用例
    fi
elif [ "$HAVE_PATHS" = 1 ]; then
    BASE_PATHS=("${PATHS[@]}")
    if [ "$MODE" = "fast" ]; then
        FILTER=(-m "not slow and not env")
    fi
else
    # 单元测试的默认范围：ops 测试 + hook 测试 + 仓库根契约测试
    BASE_PATHS=(Plugins/ops/tests Plugins/ops/hooks tests)
    [ "$MODE" = "fast" ] && FILTER=(-m "not slow and not env")
    # E2E 单独跑（最后跑）——单元跑法不收集它
    IGNORE=(--ignore=tests/e2e)
fi

# ---- 产物目录 -------------------------------------------------------------
STAMP="$(date +%Y%m%d-%H%M%S)"
if [ -n "$OUT_DIR" ]; then
    ART="$OUT_DIR"
else
    _base="${OPS_TEST_ARTIFACTS:-/tmp/c4-test-artifacts}"
    if [ "$E2E" = 1 ]; then _kind="e2e"; else _kind="unit-$MODE"; fi
    ART="$_base/$_kind-$STAMP"
fi
mkdir -p "$ART" || die "建产物目录失败：$ART"
LOG="$ART/pytest.log"
COLLECT_LOG="$ART/collect.log"
JUNIT="$ART/junit.xml"

PY="python3"
command -v "$PY" >/dev/null 2>&1 || die "容器里找不到 python3"

PYVER="$($PY -V 2>&1)"
PYPEST="$($PY -m pytest --version 2>&1 | head -1)"
GIT_HEAD="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?')"
GIT_BRANCH="$(git -C "$REPO" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"

echo "=============================================================="
echo " 容器内测试  repo=$REPO"
echo " branch=$GIT_BRANCH head=$GIT_HEAD  $PYVER / $PYPEST"
if [ "$E2E" = 1 ]; then
    echo " 模式=E2E  单元测试应先跑过（见 docs/operations/TESTING.md）"
else
    echo " 模式=单元($MODE)"
fi
echo " 路径=${BASE_PATHS[*]}"
[ "${#FILTER[@]}" -gt 0 ] && echo " 过滤=${FILTER[*]}"
[ "${#IGNORE[@]}" -gt 0 ] && echo " 排除=${IGNORE[*]}"
echo " 产物=$ART"
echo "=============================================================="

PYTEST=( "$PY" -m pytest -q "${BASE_PATHS[@]}" "${IGNORE[@]}" "${FILTER[@]}" )

if [ "$DRY" = 1 ]; then
    echo "[dry-run] ${PYTEST[*]} --junitxml=$JUNIT"
    exit 0
fi

# ---- 收集 ----------------------------------------------------------------
COLLECTED=""
DESELECTED=""
if [ "$NO_COLLECT" = 0 ]; then
    echo "→ 收集测试（${COLLECT_LOG}）"
    "$PY" -m pytest --collect-only -q "${BASE_PATHS[@]}" "${IGNORE[@]}" "${FILTER[@]}" \
        > "$COLLECT_LOG" 2>&1
    _crc=$?
    # 支持 pytest 两种汇总行：
    #   1704 tests collected in 18.51s
    #   1571/1666 tests collected (95 deselected) in 17.56s
    _summary="$(grep -E 'tests? collected' "$COLLECT_LOG" | tail -1)"
    COLLECTED="$(printf '%s' "$_summary" | sed -n 's/^\([0-9][0-9]*\)\/\?[0-9]* tests\? collected.*/\1/p')"
    DESELECTED="$(printf '%s' "$_summary" | sed -n 's/.*(\([0-9][0-9]*\) deselected).*/\1/p')"
    if [ "$_crc" -ne 0 ] && [ -z "$COLLECTED" ]; then
        echo ""
        echo "✗ 收集失败（rc=${_crc}）—— 先修收集错误再谈跑测试："
        tail -40 "$COLLECT_LOG"
        echo ""
        echo "STATUS=COLLECT_FAILED rc=$_crc log=$COLLECT_LOG"
        exit 2
    fi
    [ -n "$COLLECTED" ] || COLLECTED="?"
    echo "   collected=$COLLECTED${DESELECTED:+（deselected=${DESELECTED}）}"
fi

# ---- 执行 ----------------------------------------------------------------
echo "→ 跑测试（日志 ${LOG}）"
"${PYTEST[@]}" --junitxml="$JUNIT" > "$LOG" 2>&1
RC=$?

# ---- 统计 ----------------------------------------------------------------
# 统计以 junit.xml 为准（结构化、与 -q 输出格式解耦）；缺失时退回源码级计数。
STATS="$("$PY" - "$JUNIT" <<'PY'
import sys
from pathlib import Path
try:
    import xml.etree.ElementTree as ET
except Exception:                                   # pragma: no cover
    for _k in ("tests=0", "passed=0", "failures=0", "errors=0",
               "skipped=0", "duration=0.0", "junit=missing"):
        print(_k)
    raise SystemExit(0)
p = Path(sys.argv[1])
if not p.is_file():
    for _k in ("tests=0", "passed=0", "failures=0", "errors=0",
               "skipped=0", "duration=0.0", "junit=missing"):
        print(_k)
    raise SystemExit(0)
try:
    root = ET.parse(str(p)).getroot()
except Exception as e:                              # noqa: BLE001
    for _k in ("tests=0", "passed=0", "failures=0", "errors=0",
               "skipped=0", "duration=0.0"):
        print(_k)
    print("junit=bad:%s" % e)
    raise SystemExit(0)
attrs = root.attrib if root.tag == "testsuite" else {}
if root.tag == "testsuites":
    suites = list(root)
    def _sum(k):
        return sum(int(s.attrib.get(k) or 0) for s in suites)
    tests, failures, errors, skipped = (_sum("tests"), _sum("failures"),
                                        _sum("errors"), _sum("skipped"))
    duration = sum(float(s.attrib.get("time") or 0.0) for s in suites)
else:
    tests = int(attrs.get("tests") or 0)
    failures = int(attrs.get("failures") or 0)
    errors = int(attrs.get("errors") or 0)
    skipped = int(attrs.get("skipped") or 0)
    duration = float(attrs.get("time") or 0.0)
passed = max(0, tests - failures - errors - skipped)
print("tests=%d" % tests)
print("passed=%d" % passed)
print("failures=%d" % failures)
print("errors=%d" % errors)
print("skipped=%d" % skipped)
print("duration=%.2f" % duration)
print("junit=ok")
# 失败清单（file::test，最多 10 条）
bad = []
for tc in root.iter("testcase"):
    if tc.find("failure") is not None or tc.find("error") is not None:
        bad.append("%s::%s" % (tc.attrib.get("classname") or "?",
                               tc.attrib.get("name") or "?"))
for name in bad[:10]:
    print("FAILED " + name)
print("FAILED_COUNT=%d" % len(bad))
PY
)"
_get() { printf '%s\n' "$STATS" | sed -n "s/^$1=//p" | head -1; }
P_TESTS="$(_get tests)"; P_PASSED="$(_get passed)"; P_FAILED="$(_get failures)"
P_ERRORS="$(_get errors)"; P_SKIPPED="$(_get skipped)"; P_DUR="$(_get duration)"
FAILED_LIST="$(printf '%s\n' "$STATS" | grep '^FAILED ' | head -10 | sed 's/^FAILED //')"

# 没有收集阶段时（--no-collect），用 junit 的 tests 当 collected 的近似
[ -n "$COLLECTED" ] || COLLECTED="$P_TESTS"

echo ""
echo "=============================================================="
printf 'collected : %s\n' "${COLLECTED:-?}"
printf 'passed    : %s\n' "${P_PASSED:-0}"
printf 'failed    : %s\n' "${P_FAILED:-0}"
printf 'skipped   : %s\n' "${P_SKIPPED:-0}"
[ "${P_ERRORS:-0}" != "0" ] && printf 'errors    : %s\n' "$P_ERRORS"
printf 'duration  : %ss\n' "${P_DUR:-0}"
[ -n "$FAILED_LIST" ] && { echo "failed 列表（≤10）："; printf '  - %s\n' $FAILED_LIST; }

if [ "$RC" -ne 0 ]; then
    echo "STATUS=FAIL rc=$RC log=$LOG junit=$JUNIT"
    echo "--- 日志尾部（${LOG}）---"
    tail -40 "$LOG"
    echo "=============================================================="
    exit "$RC"
fi
if [ "${P_FAILED:-0}" != "0" ] || [ "${P_ERRORS:-0}" != "0" ]; then
    echo "STATUS=FAIL（junit 有失败但 pytest rc=0，异常）log=$LOG"
    exit 1
fi
echo "STATUS=PASS"
echo "log=$LOG"
echo "junit=$JUNIT"
echo "=============================================================="
exit 0
