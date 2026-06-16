# Keep JAXMARL Version Aligned Across Package Managers

Until Poetry is fully removed, `llm-hanabi` must use the same JAXMARL source or version across `uv`, Poetry, Docker, and GPU workflows. Development may prefer `uv`, but any temporary `third_party/jaxmarl` path override, pinned branch, pinned commit, or released JAXMARL version must be mirrored in both dependency declarations and lockfiles so seed/layout behavior cannot diverge between local and Docker-backed runs.
