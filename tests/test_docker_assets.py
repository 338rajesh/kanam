import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_docker_files_present_and_valid():
    dockerfile = REPO_ROOT / "Dockerfile"
    dockerignore = REPO_ROOT / ".dockerignore"
    entrypoint = REPO_ROOT / "scripts" / "docker-entrypoint.sh"
    runner = REPO_ROOT / "scripts" / "kanam-docker.sh"

    assert dockerfile.is_file()
    assert dockerignore.is_file()
    assert entrypoint.is_file()
    assert runner.is_file()

    assert entrypoint.stat().st_mode & stat.S_IXUSR
    assert runner.stat().st_mode & stat.S_IXUSR

    df_text = dockerfile.read_text(encoding="utf-8")
    assert "FROM python:3.14-slim AS builder-base" in df_text
    assert "FROM builder-base AS builder-core" in df_text
    assert "FROM builder-base AS builder-ui" in df_text
    assert "FROM runtime-base AS core" in df_text
    assert "FROM runtime-base AS ui" in df_text
    assert "uv sync --frozen --no-dev --no-install-project" in df_text
    assert "uv sync --frozen --no-dev --extra ui --no-install-project" in df_text
    assert "uv sync --frozen --no-dev --no-editable" in df_text
    assert "uv sync --frozen --no-dev --extra ui --no-editable" in df_text
    assert "strip --strip-unneeded" in df_text
    assert "rm -f /app/.venv/bin/kanam-ui" in df_text
    assert "-name tests" in df_text
    assert "trame_vuetify/module/v2-serve" in df_text
    assert "PYVISTA_OFF_SCREEN=true" in df_text
    assert "VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow" in df_text
    assert "TRAME_DEFAULT_HOST=0.0.0.0" in df_text
    assert "MPLCONFIGDIR=/tmp/mpl" in df_text
    assert "XDG_CACHE_HOME=/tmp/.cache" in df_text
    assert "USER kanam" in df_text
    assert "WORKDIR /workspace" in df_text

    # Ensure HEALTHCHECK python snippet compiles cleanly
    m = re.search(r'CMD \["python", "-c", "(.+)"\]', df_text)
    assert m is not None, "HEALTHCHECK python command not found in Dockerfile"
    py_code = m.group(1).encode("utf-8").decode("unicode_escape")
    compile(py_code, "<dockerfile-healthcheck>", "exec")

    di_lines = {
        line.strip()
        for line in dockerignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in (".git", ".venv", "tests", "docs", "dist", "__pycache__", "!scripts/docker-entrypoint.sh"):
        assert required in di_lines


def test_github_workflows_valid_yaml():
    ci_wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    assert "docker" in ci_wf["jobs"]
    ci_steps = str(ci_wf["jobs"]["docker"]["steps"])
    assert "kanam-core:ci" in ci_steps
    assert "kanam:ci" in ci_steps

    pub_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "docker-publish.yml").read_text(encoding="utf-8")
    )
    assert "docker-publish" in pub_wf["jobs"]
    pub_job = pub_wf["jobs"]["docker-publish"]
    assert len(pub_job["strategy"]["matrix"]["include"]) == 2
    steps_text = str(pub_job["steps"])
    assert "linux/amd64,linux/arm64" in steps_text
    assert "ghcr.io" in steps_text


def test_docker_entrypoint_syntax_and_routing(tmp_path):
    sh_bin = shutil.which("sh")
    if sh_bin is None:
        pytest.skip("POSIX sh not available")

    entrypoint = REPO_ROOT / "scripts" / "docker-entrypoint.sh"
    subprocess.run([sh_bin, "-n", str(entrypoint)], check=True)

    def make_stubs(names: tuple[str, ...], root: Path) -> Path:
        bdir = root / "bin"
        bdir.mkdir(parents=True, exist_ok=True)
        for name in names:
            stub = bdir / name
            stub.write_text(
                f"#!/usr/bin/env sh\nprintf '%s' \"{name}\"\nfor arg in \"$@\"; do printf '|%s' \"$arg\"; done\nprintf '\\n'\n",
                encoding="utf-8",
            )
            stub.chmod(0o755)
        return bdir

    def run_ep(bdir: Path, *args: str) -> str:
        env = {"PATH": f"{bdir}:/bin:/usr/bin"}
        res = subprocess.run(
            [str(entrypoint), *args],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout.strip()

    # Full UI + CLI image
    ui_bin = make_stubs(("kanam", "kanam-ui", "custom-cmd"), tmp_path / "ui")
    assert run_ep(ui_bin) == "kanam-ui|--server|--host|0.0.0.0|--port|8080|--timeout|0"
    assert run_ep(ui_bin, "generate", "config.yaml") == "kanam|generate|config.yaml"
    assert run_ep(ui_bin, "export", "batch.jsonl", "-f", "png") == "kanam|export|batch.jsonl|-f|png"
    assert run_ep(ui_bin, "stats", "final_0.json") == "kanam|stats|final_0.json"
    assert run_ep(ui_bin, "metrics", "final_0.json") == "kanam|metrics|final_0.json"
    assert run_ep(ui_bin, "--port", "9090") == "kanam-ui|--server|--host|0.0.0.0|--timeout|0|--port|9090"
    assert run_ep(ui_bin, "kanam", "--help") == "kanam|--help"
    assert run_ep(ui_bin, "kanam-ui", "--port", "8080") == "kanam-ui|--port|8080"
    assert run_ep(ui_bin, "custom-cmd", "arg1") == "custom-cmd|arg1"

    # Core CLI-only image (no kanam-ui on PATH)
    core_bin = make_stubs(("kanam",), tmp_path / "core")
    assert run_ep(core_bin) == "kanam|--help"
    assert run_ep(core_bin, "--help") == "kanam|--help"
    assert run_ep(core_bin, "generate", "config.yaml") == "kanam|generate|config.yaml"


def test_kanam_docker_runner_script(tmp_path):
    bash_bin = shutil.which("bash")
    if bash_bin is None:
        pytest.skip("bash not available")

    runner = REPO_ROOT / "scripts" / "kanam-docker.sh"
    subprocess.run([bash_bin, "-n", str(runner)], check=True)

    help_res = subprocess.run([str(runner), "--help"], check=True, capture_output=True, text=True)
    assert "--core" in help_res.stdout
    assert "--ui" in help_res.stdout

    # Stub docker CLI: inspect returns 1 when DOCKER_HAS_IMAGE != 1
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    docker_stub = stub_bin / "docker"
    docker_stub.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == \"image\" && \"$2\" == \"inspect\" ]]; then\n"
        "  [[ \"${DOCKER_HAS_IMAGE:-0}\" == \"1\" ]] && exit 0 || exit 1\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    docker_stub.chmod(0o755)

    ws = tmp_path / "ws"
    ws.mkdir()

    def run_runner(*args: str, has_image: bool) -> str:
        env = os.environ.copy()
        env["PATH"] = f"{stub_bin}:{env.get('PATH', '')}"
        env["DOCKER_HAS_IMAGE"] = "1" if has_image else "0"
        res = subprocess.run(
            [str(runner), "--dry-run", "--workspace", str(ws), *args],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout.strip()

    # 1. Missing UI image -> auto-builds target ui and maps port 8080
    out_ui_missing = run_runner("--host", "127.0.0.1", "--port", "9090", has_image=False)
    lines = out_ui_missing.splitlines()
    assert len(lines) == 2
    assert f"docker build --target ui -t kanam:latest {REPO_ROOT}" in lines[0]
    assert "-p 127.0.0.1:9090:8080" in lines[1]
    assert "KANAM_PUBLIC_HOST=127.0.0.1" in lines[1]
    assert "KANAM_PUBLIC_PORT=9090" in lines[1]
    assert f"-v {ws}:/workspace" in lines[1]
    assert lines[1].endswith("kanam:latest")

    # 2. Existing core image -> skips build, does not map port
    out_core_exists = run_runner("--core", "generate", "config.yaml", has_image=True)
    assert len(out_core_exists.splitlines()) == 1
    assert "-p " not in out_core_exists
    assert "kanam-core:latest generate config.yaml" in out_core_exists

    # 3. Missing core image -> builds target core
    out_core_missing = run_runner("--core", "stats", "out/", has_image=False)
    lines = out_core_missing.splitlines()
    assert len(lines) == 2
    assert f"docker build --target core -t kanam-core:latest {REPO_ROOT}" in lines[0]
    assert "kanam-core:latest stats out/" in lines[1]

    # 4. --build forces rebuild even if image exists
    out_force = run_runner("--build", "--core", "generate", "cfg.yaml", has_image=True)
    lines = out_force.splitlines()
    assert len(lines) == 2
    assert "docker build --target core -t kanam-core:latest" in lines[0]
