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
2. Run `test "$(pwd)" = "/home/agent/workspace"`.
3. Run `git status --short`.
4. Run `CODEX_HOME=/home/agent/.codex codex login status`.
5. Run `gh auth status`.
6. Run `test "${DOCKER_HOST:-}" = "tcp://localhost:2375"`.
7. Run `docker version`.
8. Run `mkdir -p /tmp/sandcastle-docker-smoke`.
9. Run `docker run --rm --mount type=bind,source=/home/agent/workspace,target=/workspace,readonly busybox:1.36 sh -c 'test -e /workspace/.git'`.
10. Run:
    ```sh
    cat > /tmp/sandcastle-docker-smoke/compose.yml <<'YAML'
    services:
      web:
        image: busybox:1.36
        command: sh -c "test -e /workspace/.git && mkdir -p /www && printf 'sandcastle nested compose ok\n' > /www/index.html && httpd -f -p 8080 -h /www"
        volumes:
          - type: bind
            source: /home/agent/workspace
            target: /workspace
            read_only: true
        ports:
          - "127.0.0.1:18080:8080"
    YAML
    ```
11. Run `docker compose -f /tmp/sandcastle-docker-smoke/compose.yml up -d`.
12. Run `docker compose -f /tmp/sandcastle-docker-smoke/compose.yml logs`.
13. Run `curl -fsS http://localhost:18080`.
14. Run `docker compose -f /tmp/sandcastle-docker-smoke/compose.yml down`.
15. Run `git status --short`.
16. Report whether:
   - the Docker-capable Sandcastle Sandbox works,
   - the repository stayed clean,
   - GitHub auth works,
   - Codex auth works,
   - `docker version` works,
   - the agent worktree path is `/home/agent/workspace`,
   - the nested daemon accepts `/home/agent/workspace` bind mounts,
   - `docker compose up` works,
   - `docker compose logs` works,
   - `curl localhost:18080` reaches the nested Compose service.

End with a short smoke-test summary.
