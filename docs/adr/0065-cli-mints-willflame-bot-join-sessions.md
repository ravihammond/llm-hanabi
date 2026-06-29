# CLI Mints Willflame Bot Join Sessions

The Python `hanabi-live` default play CLI owns minting per-player Research Bot Join Sessions for Willflame runtimes. After resolving config and creating the research game or table through the admin-protected control API, the CLI requests bot join credentials for each Willflame Roster Player and passes only the server URL, join credential, convention, and level into the host subprocess or compose service; Willflame runtimes do not receive the admin token and do not allocate their own seats.
