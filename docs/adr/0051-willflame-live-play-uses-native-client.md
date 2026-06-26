# Willflame Live Play Uses the Native Client

For Hanabi.live UI play, Willflame Roster Players run through the vendored Willflame native Hanabi.live client rather than the repo-owned oracle adapter used by headless cross-play eval. This keeps live play aligned with the integration path the Willflame bot was designed for, while preserving the existing adapter for fast JAXMARL-authoritative evaluation where browser/UI fidelity is not the goal.
