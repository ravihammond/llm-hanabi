---
status: accepted
---

# Game Authority Is Workflow-Specific

Interactive live play treats Hanabi.live as the authoritative source of game truth because its purpose is to exercise the real server, UI, and multiplayer flow. Headless cross-play evaluation treats JAXMARL as authoritative because fast, reproducible batch scoring does not benefit from running Hanabi.live. The repository deliberately maintains these two game-driving loops rather than forcing either workflow through an unsuitable authority.
