# Willflame Play Config Rejects Unsupported Levels

`hanabi-live play` config accepts H-Group Willflame levels 1 through 11 and 13, and rejects level 12 instead of silently downgrading it to 11 as the upstream chat command path does. `level` is valid only for `h-group`; `ref-sieve` and `playful-sieve` entries reject it because those Willflame conventions do not consume a level setting.
