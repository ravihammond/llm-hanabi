# Seat Order Is Seat-Indexed

The Seeded Initial Layout represents Seat Order as a seat-indexed list: the list index is the stable seat ID such as `agent_0`, and the value is the Roster Player index assigned to that seat. This Seat Order remains the canonical JAXMARL-owned layout data; protocol and control API payloads may also include a derived Roster Player-to-Seat ID assignment map for convenience, but that map must be derived from Seat Order rather than replacing it.
