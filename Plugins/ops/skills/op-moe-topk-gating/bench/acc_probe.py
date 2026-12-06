import sys
from pathlib import Path
CARD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CARD.parent / "_shared"))

from acc_probe import run as _run  # noqa: E402
def main(argv=None):
    return _run(argv, CARD)
if __name__ == "__main__":
    sys.exit(main())