from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy" / "nondocker"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_nondocker_deploy_templates_exist_and_use_host_addresses():
    env_template = read(DEPLOY / "env.example")
    nginx_template = read(DEPLOY / "nginx.conf")

    assert "REDIS_URL=redis://127.0.0.1:6379/0" in env_template
    assert "LLM_SERVICE_URL=http://127.0.0.1:8000" in env_template
    assert "SPEECH_SERVICE_URL=http://127.0.0.1:8001" in env_template
    assert "VISION_SERVICE_URL=http://127.0.0.1:8003" in env_template
    assert "/root/autodl-tmp/chatrobot_rebuild_workspace/chatrobot/runtime/auth.db" in env_template
    assert "/root/autodl-tmp/chatrobot_rebuild_workspace/chatrobot/models/embedding/bge-small-zh-v1.5" in env_template

    assert "proxy_pass http://127.0.0.1:8002/api/;" in nginx_template
    assert "proxy_pass http://127.0.0.1:8001/audio/;" in nginx_template
    assert "proxy_pass http://127.0.0.1:8003/ws/avatar/;" in nginx_template
    assert "cognitive_service" not in nginx_template
    assert "speech_service" not in nginx_template
    assert "vision_service" not in nginx_template


def test_nondocker_environment_check_validates_host_runtime_requirements():
    source = read(ROOT / "scripts" / "check_nondocker_env.sh")

    assert "df -Pk" in source
    assert "/root/autodl-tmp" in source
    assert "redis-stack-server" in source
    assert "redis-cli MODULE LIST" in source
    assert "grep -iq search" in source
    assert "nvidia-smi" in source
    assert "torch.cuda.is_available()" in source
    for port in ("80", "6379", "8000", "8001", "8002", "8003"):
        assert port in source


def test_nondocker_start_script_runs_services_without_docker_and_writes_ports():
    source = read(ROOT / "scripts" / "start_nondocker.sh")

    assert "docker compose" not in source
    assert "redis-stack-server" in source
    assert "redis-cli MODULE LIST" in source
    assert "grep -iq search" in source
    assert "uvicorn llm_server:app" in source
    assert "uvicorn main:app" in source
    assert "uvicorn cognitive_module.main:app" in source
    assert "uvicorn vision_server:app" in source
    assert "nohup bash -c" in source
    assert 'exec "$@"' in source
    assert ".runtime/chatrobot_ports.env" in source
    assert "REDIS_URL=\"redis://127.0.0.1:${REDIS_PORT}/0\"" in source
    assert "LLM_SERVICE_URL=\"http://127.0.0.1:${LLM_PORT}\"" in source
    assert "SPEECH_SERVICE_URL=\"http://127.0.0.1:${SPEECH_PORT}\"" in source
    assert "VISION_SERVICE_URL=\"http://127.0.0.1:${VISION_PORT}\"" in source
    assert "AUTH_DB_PATH=\"${PROJECT_ROOT}/runtime/auth.db\"" in source
    assert "EMBEDDING_MODEL_PATH=\"${MODEL_ROOT}/embedding/bge-small-zh-v1.5\"" in source
    assert "nginx" in source


def test_nondocker_start_script_clears_external_proxy_env_and_keeps_6006():
    source = read(ROOT / "scripts" / "start_nondocker.sh")
    env_template = read(DEPLOY / "env.example")
    nginx_template = read(DEPLOY / "nginx.conf")
    check_source = read(ROOT / "scripts" / "check_nondocker_env.sh")

    assert "FRONTEND_PORT=\"${FRONTEND_PORT:-6006}\"" in source
    assert "FRONTEND_PORT=6006" in env_template
    assert "listen 6006;" in nginx_template
    assert "FRONTEND_PORT=\"${FRONTEND_PORT:-6006}\"" in check_source

    assert "unset http_proxy https_proxy all_proxy" in source
    assert "unset HTTP_PROXY HTTPS_PROXY ALL_PROXY" in source
    assert "export NO_PROXY no_proxy" in source


def test_nondocker_stop_script_uses_pid_files_and_avoids_docker():
    source = read(ROOT / "scripts" / "stop_nondocker.sh")

    assert "docker compose" not in source
    assert ".runtime/nondocker" in source
    assert "kill" in source
    assert "chatrobot-nondocker.conf" in source
    assert "CHATROBOT_STOP_NGINX" in source


def test_nondocker_sync_scripts_separate_presync_from_maintenance_window():
    presync = read(ROOT / "scripts" / "pre_sync_nondocker.sh")
    maintenance = read(ROOT / "scripts" / "maintenance_sync_nondocker.sh")
    restore = read(ROOT / "scripts" / "restore_redis_nondocker.sh")

    assert "root@connect.cqa1.seetacloud.com" in presync
    assert "/root/autodl-tmp/chatrobot_rebuild_workspace" in presync
    assert "rsync" in presync
    assert "stop_chatrobot.sh" not in presync

    assert "CONFIRM_MAINTENANCE_WINDOW=1" in maintenance
    assert "./stop_chatrobot.sh" in maintenance
    assert "/mnt/data4/wca/docker/volumes/chatrobot_rebuild_redis_data/_data" in maintenance
    for item in ("runtime", "record", "data", ".env", "redis_data.tgz"):
        assert item in maintenance

    assert "CONFIRM_REDIS_RESTORE=1" in restore
    assert "/root/autodl-tmp/redis-data" in restore
    assert "redis_data.tgz" in restore
