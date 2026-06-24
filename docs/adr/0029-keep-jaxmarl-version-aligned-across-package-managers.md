# Keep JAXMARL Version Aligned Across Package Managers

Until Poetry is fully removed, `llm-hanabi` must use the same JAXMARL source or version across `uv`, Poetry, Docker, and GPU workflows. Development may prefer `uv`, but any temporary `third_party/jaxmarl` path override, pinned branch, pinned commit, or released JAXMARL version must be mirrored in both dependency declarations and lockfiles so seed/layout behavior cannot diverge between local and Docker-backed runs.

Update for issue #67: after Poetry removal, `uv` pins JAXMARL through the project-owned `ravihammond/JaxMARL@hanabi-seat-order-v1` tag as an intentional temporary fork until the Seat Order change lands upstream. This is not a permanent divergence; migrate back to an upstream JAXMARL release or commit when it contains the required behavior.
