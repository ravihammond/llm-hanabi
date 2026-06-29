# Willflame Live Runs Inside the Compose Stack

`hanabi-live` starts the live stack through Docker Compose, and Willflame clients run inside `docker-compose.hanabi-live.yml` alongside the Hanabi.live server and database. Keeping Willflame in Compose makes the live stack self-contained and avoids duplicating Hanabi.live and Willflame service dependencies in removed no-Docker startup paths.
