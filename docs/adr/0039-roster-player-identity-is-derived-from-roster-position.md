# Roster Player Identity Is Derived From Roster Position

Roster Player config should not require explicit user-authored IDs. Array position defines the numeric roster index used by seat-indexed Seat Order, and the CLI may generate stable internal IDs from that index for logs, replays, join links, bot protocol messages, and debugging; display names are cosmetic and must not be used as stable identity.
