# Python Docstrings and Comments Standard

## Purpose

This repository uses Google-style Python docstrings and professional comments for
all new and modified Python code.

This document is a repo-specific, agent-friendly standard derived from the
Google Python Style Guide. It exists to make expectations explicit enough for
Codex, Claude Code, reviewers, and linting tools to apply consistently.

This standard applies to:
- new Python files
- modified Python files
- refactors of existing Python code
- tests and test helpers, with the test-specific exceptions below

## Core Principles

1. Write for the next engineer, not for the current diff.
2. Docstrings describe the **public contract and semantics** of code.
3. Comments explain **non-obvious implementation details**, trade-offs, and
   invariants.
4. Do not write comments that merely narrate what the code already says.
5. Prefer high-value comments over weak comments.
6. All docstrings must use triple double quotes: `"""`.
7. Keep style consistent within a file.

## Repo-Level Style Decisions

Where Google allows multiple acceptable styles, this repository tightens them to
reduce ambiguity for agents and reviewers.

### Summary-line style

- Function and method docstrings should use **imperative style**:
  - `"""Return the legal actions for the current player."""`
  - `"""Compute the masked belief update."""`
- Property docstrings should use a **noun phrase**:
  - `"""The current convention name."""`
- Class docstrings should describe **what the instance represents**:
  - `"""A batched Hanabi transition emitted by the environment."""`
- Exception docstrings should describe **what the exception represents**, not
  "Raised when ...":
  - `"""The requested convention identifier is unknown."""`

### Line length and formatting

- The summary line should fit on one physical line when practical.
- The summary line should end with `.`, `?`, or `!`.
- Multi-line docstrings must have:
  1. a one-line summary
  2. a blank line
  3. the remaining body

### Types in docstrings

- Do not repeat types in docstrings when the function signature already carries
  clear type annotations.
- Include type information only when it is not otherwise obvious or when the
  semantic meaning of the type needs explanation.

## Required Docstrings

## Module Docstrings

### Non-test modules

Every non-test Python module must begin with a module docstring describing:
- the module’s purpose
- the main abstractions it defines
- important usage constraints, if any
- notable execution assumptions, if any

Good module docstrings are especially important for modules that contain:
- environment interfaces
- training loops
- evaluation pipelines
- convention logic
- serialization or checkpoint logic
- FastAPI routes
- stateful utilities
- numerically sensitive code

### Test modules

Add a test module docstring to provide real information, such
as:
- unusual setup requirements
- golden-file regeneration instructions
- environment or hardware assumptions
- why the test suite is structured unusually

Do not add pointless test module docstrings such as:
- `"""Tests for foo.bar."""`

## Function and Method Docstrings

A docstring is required for every function or method that is any of the
following:

- part of the public API
- nontrivial in size
- non-obvious in logic
- stateful or side-effecting
- performs I/O
- transforms shapes, masks, logits, tensors, or nested pytrees in non-obvious ways
- encodes conventions, invariants, or algorithmic assumptions
- would require explanation in code review

A one-line docstring is acceptable only when:
- the function is simple
- the name and signature are already informative
- there are no special arguments, return semantics, side effects, shape
  assumptions, failure modes, or caveats that need explanation

### Private helpers

Private helpers should still receive docstrings when they are:
- nontrivial
- reused
- shape-sensitive
- numerically subtle
- easy to misuse
- implementing domain logic that is not obvious from the name alone

Do not omit a docstring purely because a symbol is private.

### Overridden methods

An overridden method may omit a docstring when all of the following are true:
- it is a true override of a documented base method
- it is explicitly marked with `@override`
- it does not materially refine or change the inherited contract

If the override adds side effects, narrows assumptions, changes semantics, or
needs extra usage notes, document those differences in the overriding method.

## Class Docstrings

All public classes must have a class docstring.

The class docstring should describe:
- what the class represents
- the abstraction boundary
- important lifecycle or state semantics
- notable mutability, caching, or ownership rules, if relevant

When a class exposes public attributes (excluding properties), document them in
an `Attributes:` section.

### `__init__` docstrings

Add an `__init__` docstring when the constructor needs to explain:
- argument semantics beyond the class docstring
- initialization side effects
- validation behaviour
- ownership or copying semantics
- deferred setup or lazy initialization

Avoid redundant `__init__` docstrings that simply restate obvious constructor
arguments already explained by the class docstring.

## Properties

Property docstrings should be noun phrases, not imperative sentences.

Good:
- `"""The active player index."""`

Bad:
- `"""Return the active player index."""`

## What Docstrings Must Contain

Docstrings should help a reader use the code correctly **without reading the
implementation**.

They should document, where relevant:
- behaviour
- inputs and their semantics
- outputs and their semantics
- side effects
- mutation
- ownership / aliasing behaviour
- shape expectations
- batching assumptions
- randomness / PRNG semantics
- caching behaviour
- error conditions
- invariants the caller must respect

Docstrings should generally **not** explain implementation mechanics unless the
mechanics are part of correct usage.

Implementation details that matter mainly to maintainers belong in comments near
the code.

## Standard Sections

Use the following Google-style sections when they add information.

### `Args:`

Use `Args:` when parameter semantics are not fully obvious from the signature.

Each argument entry should:
- use the parameter name exactly
- begin with the name followed by a colon
- explain meaning, not just type
- document allowed values, shapes, conventions, or ownership semantics when relevant

Example:

```python
def score_action(
    logits: jnp.ndarray,
    legal_mask: jnp.ndarray,
    temperature: float,
) -> jnp.ndarray:
    """Score actions under a masked softmax policy.

    Args:
        logits: Unnormalized action scores with shape [num_actions].
        legal_mask: Boolean mask indicating which actions are currently legal.
        temperature: Softmax temperature. Must be strictly positive.

    Returns:
        Normalized action probabilities with illegal actions zeroed out.
    """
```

### `Returns:`

Use `Returns:` when:
- the return value needs semantic explanation
- the function returns a structured object
- the opening sentence does not already fully describe the return value

Do not create fake named return values for tuple returns. Describe the tuple as
a tuple.

### `Yields:`

Use `Yields:` for generators. Document the values produced by `next()`, not the
generator object itself.

### `Raises:`

Use `Raises:` when the function raises exceptions that matter to the caller.

Do not list every incidental low-level exception. List the meaningful contract
surface:
- validation errors
- unsupported modes
- invariant violations
- missing resources
- user-visible failure conditions

### `Attributes:`

Use `Attributes:` in class docstrings for public attributes.

### `Examples:`

Use `Examples:` sparingly when example usage materially improves clarity, such as:
- subtle constructor usage
- tensor shape conventions
- unusual call sequencing
- tricky environment setup

### `Notes:`

Use `Notes:` sparingly for important caveats that do not fit naturally into
`Args`, `Returns`, or `Raises`.

## Commenting Standard

## What comments are for

Comments exist to explain:
- why a piece of code exists
- why the implementation is correct
- what invariant is being preserved
- why an approach was chosen over alternatives
- what is subtle, surprising, or easy to break

In this repository, comments are especially valuable around:
- masking logic
- convention legality checks
- belief updates
- indexing logic
- tensor / array shape manipulation
- JAX transformation constraints (`jit`, `vmap`, `scan`, etc.)
- non-obvious mutation or state threading
- caching and memoization
- numerical stability logic
- serialization compatibility assumptions

## What comments must not do

Do not write comments that merely paraphrase the code.

Bad:
```python
# Increment t by one.
t += 1
```

Bad:
```python
# Loop over players.
for player in players:
    ...
```

Bad:
```python
# Check if the action is legal.
if legal_mask[action]:
    ...
```

## Good comment patterns

Good comments usually explain one of:
- why the branch exists
- what invariant is being protected
- what non-obvious assumption is in force
- why a mathematically or experimentally motivated trick is needed
- why a shape transformation is correct
- why a workaround exists
- why a cached value is safe to reuse

Good:
```python
# We mask before temperature scaling so illegal actions remain exactly zero
# after normalization instead of merely becoming very unlikely.
```

Good:
```python
# `scan` carries the hidden state explicitly because mutating the outer scope
# breaks JAX tracing and produces incorrect compiled behaviour.
```

Good:
```python
# Convention IDs are stable across checkpoints; do not reorder this table
# without a migration path.
```

## Inline comments

Inline comments are allowed only when they genuinely improve local clarity.

They should:
- be brief
- be at least two spaces after the code
- be grammatically correct when sentence-like
- not restate the obvious

Good:
```python
if x & (x - 1) == 0:  # True when x is 0 or a power of two.
    ...
```

## Grammar and professionalism

All comments and docstrings must:
- use correct spelling
- use correct grammar
- use professional tone
- be readable as prose

Fragments are acceptable only when clearly better than a full sentence.

## Research-code guidance for this repository

Because this codebase contains RL, JAX, environment, and convention logic,
docstrings and comments should explicitly document the things that are hardest to
recover from the code alone.

When relevant, document:
- expected tensor / array shapes
- batch dimensions
- dtype assumptions
- masking semantics
- legality assumptions
- PRNG key consumption / splitting behaviour
- whether outputs are normalized, masked, clipped, or log-scaled
- whether a function mutates state or returns a new value
- whether ordering is semantically meaningful
- whether a table, enum, or convention mapping must remain checkpoint-stable

## Examples

### Good public function docstring

```python
def legal_convention_actions(
    state: HanabiState,
    convention: ConventionProgram,
) -> jnp.ndarray:
    """Return the action-legal mask induced by a convention program.

    The returned mask is a subset of the environment's ordinary legal-action
    mask. This function never enables an action that the environment marks as
    illegal.

    Args:
        state: Current environment state.
        convention: Executable convention constraints for the acting player.

    Returns:
        A boolean mask with shape [num_actions] whose true entries are the
        actions allowed by both the environment and the convention.

    Raises:
        ValueError: If the convention references an unknown action symbol.
    """
```

### Good private helper docstring

```python
def _flatten_partner_belief(logits: jnp.ndarray) -> jnp.ndarray:
    """Flatten partner-belief logits into the canonical comparison order.

    This helper preserves the checkpoint-visible ordering expected by the legacy
    evaluation pipeline.
    """
```

### Good class docstring

```python
class TransitionBatch:
    """A batched transition emitted by Hanabi environment rollout.

    Attributes:
        observations: Batched agent observations.
        actions: Chosen actions for each environment instance.
        rewards: Scalar rewards aligned with `actions`.
        dones: Terminal flags for each environment instance.
    """
```

### Good property docstring

```python
@property
def active_player(self) -> int:
    """The player index whose turn is currently being evaluated."""
```

## Anti-patterns

Avoid the following:

- docstrings that just rename the symbol
- comments that narrate obvious code
- stale comments that no longer match implementation
- verbose boilerplate with no semantic content
- documenting implementation mechanics in docstrings when the caller does not
  need them
- omitting comments around tricky indexing, masking, or invariants because the
  code "looks short"
- writing weak filler comments to satisfy a perceived quota

## Minimum expectations for agent-authored Python changes

When adding or modifying Python code, the agent must:

1. Add or improve docstrings for all affected public classes and public
   functions.
2. Add docstrings for any affected private helpers whose logic is non-obvious.
3. Add comments around tricky logic, invariants, indexing, shape transforms, or
   numerical subtleties.
4. Remove or rewrite stale, misleading, or low-value comments in touched areas.
5. Keep docstring and comment wording professional and grammatically correct.
6. Prefer improving adjacent documentation when touching old code that falls
   clearly below this standard.

## Review checklist

Before considering Python work complete, verify all of the following:

- Non-test Python modules begin with a useful module docstring.
- Public classes have class docstrings.
- Public functions and methods have appropriate docstrings.
- Non-obvious private helpers have docstrings.
- Summary lines are concise and end with punctuation.
- `Args`, `Returns`, `Yields`, `Raises`, and `Attributes` are used where needed.
- Comments explain non-obvious logic rather than narrating code.
- Shapes, invariants, side effects, and failure modes are documented when relevant.
- No touched comments are stale or misleading.
- No touched docstrings merely restate the name of the symbol.

## Intended Tooling

This document is written to pair with repository enforcement such as:
- `pylint`
- Ruff docstring checks configured for Google-style docstrings
- `pydoclint` for docstring/signature consistency
- pre-commit hooks
- CI validation
