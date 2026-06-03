from __future__ import annotations

import os
import sys
from pathlib import Path


CHATROBOT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = CHATROBOT_ROOT.parent
SCOPEMEM_SRC = WORKSPACE_ROOT / "memory" / "ScopeMem" / "src"
if (SCOPEMEM_SRC / "scopemem" / "__init__.py").exists() and str(SCOPEMEM_SRC) not in sys.path:
    sys.path.insert(0, str(SCOPEMEM_SRC))


os.environ.setdefault("AUTH_ENABLED", "0")
os.environ.setdefault("AUTH_ALLOW_ANONYMOUS", "1")
os.environ.setdefault("AUTH_TOKEN_SECRET", "chatrobot-test-secret")
os.environ.setdefault("AUTH_DB_PATH", "/tmp/chatrobot_test_auth.db")
os.environ.setdefault("CHATROBOT_ENGINEERING_DB_PATH", "/tmp/chatrobot_test_engineering.db")
os.environ.setdefault("SINGLE_USER_MODE", "false")
