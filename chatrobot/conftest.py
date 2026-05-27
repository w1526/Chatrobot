from __future__ import annotations

import os


os.environ.setdefault("AUTH_ENABLED", "0")
os.environ.setdefault("AUTH_ALLOW_ANONYMOUS", "1")
os.environ.setdefault("AUTH_TOKEN_SECRET", "chatrobot-test-secret")
os.environ.setdefault("AUTH_DB_PATH", "/tmp/chatrobot_test_auth.db")
os.environ.setdefault("SINGLE_USER_MODE", "false")
