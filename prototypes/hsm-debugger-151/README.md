# HSM debugger prototype

Throwaway UI prototype for “Prototype embedded HSM diagnostics in
Hanabi.live”.

The question is answered by three structurally different game-screen variants,
switchable with `?variant=a`, `?variant=b`, and `?variant=c`. The floating
prototype controls also expose the presentation scenarios inherited from
“Define unresolved-diagnosis display in Hanabi.live”.

Run from the repository root:

```sh
uv run python -m http.server 4173
```

Then open:

```text
http://127.0.0.1:4173/prototypes/hsm-debugger-151/
```

This route is intentionally static and read-only. It does not call the
Hanabi.live server, change the game-authority legal-action mask, or represent
an implementation plan.
