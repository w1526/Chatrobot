#!/usr/bin/env python3
"""One-off multi-user concurrency probe for the text chat API."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
import uuid
from dataclasses import dataclass
from typing import Any
from urllib import error, request


CHAT_PATH = "/api/chat/text"
DEFAULT_MESSAGES = (
    "我叫{name}",
    "我喜欢听川剧",
    "我叫什么？",
    "我喜欢什么？",
)


@dataclass
class TurnResult:
    user_id: str
    requested_session_id: str
    text: str
    ok: bool
    status: int | None
    elapsed_ms: float
    response: str
    error: str = ""
    response_session_id: str = ""
    raw: dict[str, Any] | None = None


@dataclass
class TestUser:
    name: str
    user_id: str
    session_id: str
    token: str


def post_json(
    url: str,
    payload: dict[str, Any],
    timeout: float,
    token: str = "",
) -> tuple[int, dict[str, Any], float]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = request.Request(
        url,
        data=body,
        headers=headers,
        method="POST",
    )
    start = time.perf_counter()
    with request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        data = json.loads(raw.decode("utf-8"))
        return int(resp.status), data, elapsed_ms


def register_user(base_url: str, name: str, run_id: str, timeout: float) -> TestUser:
    username = f"concurrency_{run_id}_{name}"
    password = f"Concurrency-{run_id}-123456"
    url = base_url.rstrip("/") + "/api/auth/register"
    _, data, _ = post_json(
        url,
        {"username": username, "password": password, "display_name": name},
        timeout,
    )
    token = str(data.get("access_token") or "")
    user = data.get("user") or {}
    user_id = str(user.get("id") or "")
    if not token or not user_id:
        raise RuntimeError(f"failed to register {username}: {data}")
    return TestUser(
        name=name,
        user_id=user_id,
        session_id=f"concurrency-{run_id}-{name}",
        token=token,
    )


def run_turn(base_url: str, user: TestUser, text: str, timeout: float) -> TurnResult:
    url = base_url.rstrip("/") + CHAT_PATH
    try:
        status, data, elapsed_ms = post_json(
            url,
            {"session_id": user.session_id, "text": text},
            timeout,
            token=user.token,
        )
        response = str(data.get("response") or "")
        response_session_id = str(data.get("session_id") or "")
        ok = 200 <= status < 300 and bool(response.strip())
        return TurnResult(
            user_id=user.user_id,
            requested_session_id=user.session_id,
            text=text,
            ok=ok,
            status=status,
            elapsed_ms=elapsed_ms,
            response=response,
            response_session_id=response_session_id,
            raw=data,
            error="" if ok else "empty_response",
        )
    except error.HTTPError as exc:
        elapsed_ms = 0.0
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            detail = str(exc)
        return TurnResult(user.user_id, user.session_id, text, False, exc.code, elapsed_ms, "", detail[:500])
    except Exception as exc:
        return TurnResult(user.user_id, user.session_id, text, False, None, 0.0, "", repr(exc))


def run_user(base_url: str, user: TestUser, timeout: float) -> list[TurnResult]:
    results: list[TurnResult] = []
    for tmpl in DEFAULT_MESSAGES:
        text = tmpl.format(name=user.name)
        results.append(run_turn(base_url, user, text, timeout))
    return results


def analyze_isolation(results: list[TurnResult], users: list[TestUser]) -> tuple[list[str], list[str]]:
    isolation_issues: list[str] = []
    recall_misses: list[str] = []
    by_user: dict[str, list[TurnResult]] = {}
    for item in results:
        by_user.setdefault(item.user_id, []).append(item)

    name_by_user_id = {user.user_id: user.name for user in users}
    names = [user.name for user in users]
    for user_id, turns in by_user.items():
        expected_name = name_by_user_id.get(user_id, "")
        others = [name for name in names if name != expected_name]
        for turn in turns:
            if turn.response_session_id and turn.response_session_id != user_id:
                isolation_issues.append(
                    f"{user_id}: response session_id={turn.response_session_id!r} differs from authenticated user"
                )
            leaked = [name for name in others if name in turn.response]
            if leaked:
                isolation_issues.append(f"{user_id}: response to {turn.text!r} mentions other users {leaked}")

        name_questions = [turn for turn in turns if turn.text == "我叫什么？" and turn.ok]
        for turn in name_questions:
            if expected_name not in turn.response:
                recall_misses.append(f"{user_id}: name recall did not mention {expected_name}: {turn.response[:160]!r}")

        preference_questions = [turn for turn in turns if turn.text == "我喜欢什么？" and turn.ok]
        for turn in preference_questions:
            if "川剧" not in turn.response:
                recall_misses.append(f"{user_id}: preference recall did not mention 川剧: {turn.response[:160]!r}")

    return isolation_issues, recall_misses


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8002")
    parser.add_argument("--users", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    if args.users < 1 or args.users > 10:
        raise SystemExit("--users must be between 1 and 10")

    run_id = uuid.uuid4().hex[:8]
    user_names = [f"用户{i:03d}" for i in range(1, args.users + 1)]
    users = [register_user(args.base_url, name, run_id, args.timeout) for name in user_names]
    started = time.perf_counter()
    all_results: list[TurnResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.users) as executor:
        futures = [
            executor.submit(run_user, args.base_url, user, args.timeout)
            for user in users
        ]
        for fut in concurrent.futures.as_completed(futures):
            all_results.extend(fut.result())
    wall_ms = (time.perf_counter() - started) * 1000.0

    ok_results = [item for item in all_results if item.ok]
    failed_results = [item for item in all_results if not item.ok]
    elapsed = [item.elapsed_ms for item in ok_results if item.elapsed_ms > 0]
    isolation_issues, recall_misses = analyze_isolation(all_results, users)

    report = {
        "api_path": CHAT_PATH,
        "base_url": args.base_url,
        "run_id": run_id,
        "simulated_users": args.users,
        "total_requests": len(all_results),
        "success_requests": len(ok_results),
        "failed_requests": len(failed_results),
        "average_response_ms": round(statistics.mean(elapsed), 2) if elapsed else None,
        "slowest_response_ms": round(max(elapsed), 2) if elapsed else None,
        "wall_time_ms": round(wall_ms, 2),
        "isolation_issue_count": len(isolation_issues),
        "isolation_issues": isolation_issues[:50],
        "recall_miss_count": len(recall_misses),
        "recall_misses": recall_misses[:50],
        "failures": [
            {
                "user_id": item.user_id,
                "requested_session_id": item.requested_session_id,
                "text": item.text,
                "status": item.status,
                "error": item.error,
            }
            for item in failed_results
        ],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not failed_results and not isolation_issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
