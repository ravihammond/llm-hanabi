# Willflame Config Uses Kebab-Case Convention Names

`hanabi-live play` config accepts every convention supported by the vendored Willflame bot, but exposes them with kebab-case names: `h-group`, `ref-sieve`, and `playful-sieve`. The live runner normalizes those public config names to Willflame's upstream convention identifiers, keeping YAML consistent with the rest of the repo while avoiding a partial H-Group-only surface.
