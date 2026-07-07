This is a Docker-capable Sandcastle smoke test.

Rules:
- Do not modify repository files.
- Do not commit anything.
- Do not open or close GitHub issues.
- Do not create branches manually.
- Only write to /tmp.
- Run the commands sequentially, not in parallel.
- Do not output the normal completion signal.

Task:
1. Run `pwd`.
2. Run `test -d .git -o -f .git`.
3. Run `git status --short`.
4. Run `CODEX_HOME=/home/agent/.codex codex login status`.
5. Run `gh auth status`.
6. Run `test "${DOCKER_HOST:-}" = "unix:///run/sandcastle/docker.sock"`.
7. Run `docker version`.
8. Run `mkdir -p /tmp/sandcastle-docker-smoke`.
9. Run `repo_path="$(pwd)"`.
10. Run `docker run --rm --mount type=bind,source="$repo_path",target=/workspace,readonly busybox:1.36 sh -c 'test -e /workspace/.git -o -d /workspace/.git'`.
11. Run:
    ```sh
    cat > /tmp/sandcastle-docker-smoke/compose.yml <<YAML
    services:
      web:
        image: busybox:1.36
        command: sh -c "test -e /workspace/.git && mkdir -p /www && printf 'sandcastle nested compose ok\n' > /www/index.html && httpd -f -p 8080 -h /www"
        volumes:
          - type: bind
            source: ${repo_path}
            target: /workspace
            read_only: true
        ports:
          - "127.0.0.1:18080:8080"
    YAML
    ```
12. Run `docker compose -f /tmp/sandcastle-docker-smoke/compose.yml up -d`.
13. Run `docker compose -f /tmp/sandcastle-docker-smoke/compose.yml logs`.
14. Run `curl -fsS http://localhost:18080`.
15. Run `docker compose -f /tmp/sandcastle-docker-smoke/compose.yml down`.
16. Run `git status --short`.
17. Report whether:
   - the Docker-capable Sandcastle Sandbox works,
   - the repository stayed clean,
   - GitHub auth works,
   - Codex auth works,
   - `docker version` works,
   - the agent worktree is a git checkout,
   - the host Docker daemon accepts agent worktree bind mounts,
   - `docker compose up` works,
   - `docker compose logs` works,
   - `curl localhost:18080` reaches the brokered Compose service through agent-local localhost.

End with a short smoke-test summary.
