# CLI Overrides Config File

Every meaningful game config setting should be overridable from the `hanabi-live` CLI, with CLI values taking precedence over the config file before validation and layout resolution. Common fields should have explicit named flags, while uncommon or nested fields should be reachable through a generic dot-path override such as `--set game.chat_enabled=true`; the resolved config written to session artifacts and replay metadata must include those overrides so the executed game can be reproduced from the artifact rather than from the original file alone.
