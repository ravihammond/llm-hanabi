# Hanabi.live Sees Uniform Bot Players

The Python `hanabi-live` default play layer distinguishes configured bot kinds such as `random`, `model`, and `willflame`, but the Hanabi.live server and UI should see all of them as uniform bot Roster Players. From the fork's perspective there are humans who play through the UI and bots that expose the same bot-seat interface; runtime-specific details stay in the Python runner unless needed for display names or local artifacts.
