# Player Config Uses Human Bot Discriminators and Model Paths

Each Roster Player config should explicitly declare `type: human` or `type: bot`. Human players declare `location: local` or `location: remote`; bot players do not declare a runtime and instead carry a direct `model_path` field, so multiple bot Roster Players can use the same model by repeating the same path without introducing a separate profile indirection.
