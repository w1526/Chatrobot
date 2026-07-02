# Non-Docker Deployment

This directory contains host-process deployment templates for the restricted
new server where nested containers cannot run.

Basic flow:

1. Run `scripts/pre_sync_nondocker.sh` from the old server to copy code,
   models, and ScopeMem without stopping production.
2. On the new server, copy `deploy/nondocker/env.example` to `.env`, fill
   secrets, and run `scripts/check_nondocker_env.sh`.
3. Run `scripts/start_nondocker.sh` on the new server and verify with
   `scripts/smoke_test.sh`.
4. Only after preflight succeeds, run `scripts/maintenance_sync_nondocker.sh`
   from the old server with `CONFIRM_MAINTENANCE_WINDOW=1`.
5. Run `scripts/restore_redis_nondocker.sh` on the new server with
   `CONFIRM_REDIS_RESTORE=1`, restart, smoke test, then switch traffic.

The old server should not be cleaned up until the new server has carried
production traffic successfully.
