# Use Explicit JAXMARL Path Dependency During Development

During Seeded Initial Layout development, `third_party/jaxmarl` should be wired as an explicit path dependency in both `uv` and Poetry rather than injected through `PYTHONPATH` or ad hoc import ordering. The active JAXMARL source must be visible in dependency declarations and lockfiles, `hanabi-live doctor` must verify it, and both package managers should later move together to the same released JAXMARL version once the upstream feature lands.
