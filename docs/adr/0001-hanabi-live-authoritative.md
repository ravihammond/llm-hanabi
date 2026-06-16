# Hanabi.live Owns MVP Game Authority

The local Hanabi.live CLI will treat the Hanabi.live server as the authoritative source of game truth for MVP play, because the feature is meant to exercise the real Hanabi.live UI and multiplayer flow rather than a parallel JAXMARL game loop. Bots therefore consume public Hanabi.live events through a Bot Game Mirror that reconstructs policy-facing state for inference, accepting extra translation complexity in exchange for UI and protocol fidelity.
