# Willflame Runtime Placement Follows the Selected Runner

`hanabi-live` defaults to play mode, keeps `--runner native` as the default, and supports Willflame in both runner modes. With `--runner native`, Willflame clients run as host-side Node subprocesses using the vendored `third_party/willflame-bot` checkout directly. With `--runner compose`, Willflame runs inside `docker-compose.hanabi-live.yml` alongside the Hanabi.live server and database. This preserves the native runner for sandcastle-container workflows while keeping compose-selected sessions self-contained.
