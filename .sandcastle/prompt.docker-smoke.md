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
2. Run `git status --short`.
3. Run `CODEX_HOME=/home/agent/.codex codex login status`.
4. Run `gh auth status`.
5. Run `docker version`.
6. Run `mkdir -p /tmp/sandcastle-docker-smoke`.
7. Run `printf 'FROM busybox:1.36\nCMD ["sh", "-c", "echo sandcastle nested docker run ok"]\n' > /tmp/sandcastle-docker-smoke/Dockerfile`.
8. Run `docker build -t sandcastle-docker-smoke:local /tmp/sandcastle-docker-smoke`.
9. Run `docker run --rm sandcastle-docker-smoke:local`.
10. Report whether:
   - the Docker-capable Sandcastle Sandbox works,
   - the repository stayed clean,
   - GitHub auth works,
   - Codex auth works,
   - `docker version` works,
   - `docker build` works,
   - `docker run` works.

End with a short smoke-test summary.
