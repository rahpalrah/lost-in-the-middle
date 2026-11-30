#!/usr/bin/env python3
"""RM3-RAG++ launcher: run without installing.

    python rm3rag.py --help
    python rm3rag.py ask contract.pdf "What is the notice period?"

The implementation is src/longdoc/rm3.py (also installed as the ``rm3rag`` command).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from longdoc.rm3 import main

if __name__ == "__main__":
    raise SystemExit(main())
