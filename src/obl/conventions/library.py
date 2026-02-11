"""
conventions/library.py

ConventionLibraryVerifier is the *only* place where "union" logic lives.

It interprets the top-level JSON:

CONVENTIONS = [
  [atom0, atom1, ...],   # convention_index = 0
  [atom0],               # convention_index = 1
  [atom0, atom1, atom2], # convention_index = 2
]

Each atom is routed to an implementation using the registry (decorators).
The verifier then ORs:
- applies = OR over atom_applies(...)
- mask    = OR over atom_action_mask(...)

JAX-safe dispatch
-----------------
- Each atom carries an integer type_id (computed at Python init time).
- We call jax.lax.switch(type_id, branches, operand) to pick the correct
  implementation inside jit/vmap.

IMPORTANT:
- lax.switch requires that *all branches return the same pytree structure,
  shapes, and dtypes*. Therefore, we force every mask branch to return
  bool[N_ACTIONS] even if an implementation mistakenly returns float/int.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple, Type

import jax
import jax.numpy as jnp
import jaxmarl

from conventions.base import BaseConventionVerifier, N_ACTIONS
from conventions.registry import get_convention_registry, import_all_convention_modules


@dataclass(frozen=True)
class _TypeTable:
    """Holds the static type mapping for dispatch."""
    id_to_name: Tuple[str, ...]
    name_to_id: Dict[str, int]
    id_to_class: Tuple[Type[Any], ...]
    id_to_param_size: Tuple[int, ...]
    max_param_size: int


class ConventionLibraryVerifier(BaseConventionVerifier):
    """
    A verifier over a *library* of conventions, where each convention index is a
    set/union of atoms.

    This verifier is what you plug into your wrapper/training code.
    Individual convention implementations (unit/convention_1/...) do NOT contain union logic.
    """

    def __init__(self, conventions: Sequence[Sequence[Any]], *, package_name: str = "conventions"):
        """
        Parameters
        ----------
        conventions:
            Top-level list of convention entries, where each entry is a list of atoms.
        package_name:
            Package to auto-import for registration (defaults to "conventions").
        """
        # Ensure all convention-type modules are imported so registry is populated.
        import_all_convention_modules(package_name)

        if not isinstance(conventions, (list, tuple)) or len(conventions) == 0:
            raise ValueError("CONVENTIONS must be a non-empty list of convention entries.")

        # Normalize: each entry must be a list/tuple of atoms.
        normalized: List[List[Any]] = []
        for entry in conventions:
            if isinstance(entry, (list, tuple)):
                if len(entry) == 0:
                    raise ValueError("Each convention entry must contain at least one atom.")
                normalized.append(list(entry))
            else:
                raise ValueError(
                    "Each convention entry must be a list of atoms (e.g. [[...], 'unit'])."
                )

        self.num_conventions = int(len(normalized))
        self._conventions_py = normalized  # kept for string labels/debugging

        # Build dispatch type table from registry.
        self._type_table = self._build_type_table()

        # Build padded atom tables (static shapes for JIT).
        max_atoms = max(len(entry) for entry in normalized)
        self._max_atoms = int(max_atoms)

        K = self.num_conventions
        J = self._max_atoms
        P = self._type_table.max_param_size

        # 0 is reserved for "__null__" (padding).
        atom_type_ids = jnp.zeros((K, J), dtype=jnp.int32)
        atom_params = jnp.zeros((K, J, P), dtype=jnp.int32)

        # Fill tables in Python (init-time only).
        for k, entry in enumerate(normalized):
            for j, atom in enumerate(entry):
                type_name, atom_payload = self._parse_atom(atom)
                if type_name not in self._type_table.name_to_id:
                    raise ValueError(
                        f"Unknown convention atom type '{type_name}'. "
                        f"Known types: {list(self._type_table.name_to_id.keys())}"
                    )
                type_id = self._type_table.name_to_id[type_name]
                cls = self._type_table.id_to_class[type_id]
                psize = self._type_table.id_to_param_size[type_id]

                # Encode params, then pad to P.
                raw = cls.encode_params(atom_payload) if psize > 0 else jnp.zeros((0,), dtype=jnp.int32)
                raw = raw.astype(jnp.int32)

                if raw.shape[0] != psize:
                    raise ValueError(
                        f"{type_name}.encode_params returned shape {tuple(raw.shape)}, "
                        f"expected ({psize},)."
                    )

                padded = jnp.zeros((P,), dtype=jnp.int32)
                if psize > 0:
                    padded = padded.at[:psize].set(raw)

                atom_type_ids = atom_type_ids.at[k, j].set(jnp.int32(type_id))
                atom_params = atom_params.at[k, j].set(padded)

        self._atom_type_ids = atom_type_ids  # (K, J)
        self._atom_params = atom_params      # (K, J, P)

        # Build switch branches (static Python tuples of callables).
        self._applies_branches = self._build_applies_branches()
        self._mask_branches = self._build_mask_branches()

    # ------------------------------------------------------------------
    # Parsing + type-table construction
    # ------------------------------------------------------------------

    def _parse_atom(self, atom: Any) -> Tuple[str, Any]:
        """
        Parses an atom spec into (type_name, payload_for_encode_params).

        Supported forms
        ---------------
        - Unit atom: ["C","R","P",4] => ("unit", atom)
        - Bare type: "convention_1"  => ("convention_1", None)
        - Typed atom: ["convention_2", X] => ("convention_2", X) (optional extension)
        """
        # Bare string type: "convention_1"
        if isinstance(atom, str):
            return atom, None

        if isinstance(atom, (list, tuple)):
            if len(atom) == 0:
                raise ValueError("Unrecognized atom format: atom cannot be an empty list.")

            # Unit atoms start with hint_kind: "C" (colour) or "N" (number).
            if isinstance(atom[0], str) and atom[0] in ("C", "N"):
                return "unit", list(atom)

            # Typed atom: ["type_name", payload...]
            if isinstance(atom[0], str):
                type_name = atom[0]
                payload = None
                if len(atom) == 2:
                    payload = atom[1]
                elif len(atom) > 2:
                    payload = list(atom[1:])
                return type_name, payload

        raise ValueError(f"Unrecognized atom format: {atom!r}")

    def _build_type_table(self) -> _TypeTable:
        """
        Builds a deterministic mapping name <-> id for JAX switch dispatch.

        id 0 is reserved for "__null__" (padding).
        Other ids are assigned by sorted convention names.
        """
        registry = get_convention_registry()

        # Deterministic order.
        names = sorted(registry.keys())

        # Reserve id 0 for null.
        id_to_name: List[str] = ["__null__"] + names
        name_to_id = {name: i for i, name in enumerate(id_to_name)}

        # id_to_class[0] is a null backend implemented inline via branches.
        # For typing simplicity we still store a placeholder at index 0.
        id_to_class: List[Type[Any]] = [object] + [registry[n] for n in names]

        id_to_param_size: List[int] = [0]
        for n in names:
            cls = registry[n]
            psize = int(getattr(cls, "PARAM_SIZE", 0))
            id_to_param_size.append(psize)

        max_param_size = int(max(id_to_param_size)) if len(id_to_param_size) > 0 else 0

        return _TypeTable(
            id_to_name=tuple(id_to_name),
            name_to_id=name_to_id,
            id_to_class=tuple(id_to_class),
            id_to_param_size=tuple(id_to_param_size),
            max_param_size=max_param_size,
        )

    # ------------------------------------------------------------------
    # Switch-branch building
    # ------------------------------------------------------------------

    def _build_applies_branches(self):
        """Builds branches for lax.switch that return a bool scalar."""
        branches = []

        def null_branch(operand):
            # Force scalar bool
            return jnp.array(False, dtype=jnp.bool_)

        branches.append(null_branch)

        for type_id in range(1, len(self._type_table.id_to_name)):
            cls = self._type_table.id_to_class[type_id]
            psize = self._type_table.id_to_param_size[type_id]

            def make_branch(_cls, _psize: int):
                def branch(operand):
                    state, params_P = operand
                    params = params_P[:_psize] if _psize > 0 else params_P[:0]
                    
                    out = _cls.atom_applies(state, params)
                    out = jnp.asarray(out, dtype=jnp.bool_)
                    # Enforce scalar shape; will error loudly if impl returns wrong shape.
                    return jnp.reshape(out, ())
                return branch

            branches.append(make_branch(cls, psize))

        return tuple(branches)

    def _build_mask_branches(self):
        """
        Builds branches for lax.switch that return an (N_ACTIONS,) bool mask.

        Fix #1 (mandatory):
        We force every branch to return dtype=bool and shape=(N_ACTIONS,).
        This prevents lax.switch from erroring when one convention returns float32.
        """
        branches = []

        def null_branch(operand):
            return jnp.zeros((N_ACTIONS,), dtype=jnp.bool_)

        branches.append(null_branch)

        for type_id in range(1, len(self._type_table.id_to_name)):
            cls = self._type_table.id_to_class[type_id]
            psize = self._type_table.id_to_param_size[type_id]

            def make_branch(_cls, _psize: int):
                def branch(operand):
                    state, params_P = operand
                    params = params_P[:_psize] if _psize > 0 else params_P[:0]

                    mask = _cls.atom_action_mask(state, params)

                    # ---- FIX #1: force bool[N_ACTIONS] no matter what the impl returns ----
                    mask = jnp.asarray(mask, dtype=jnp.bool_)
                    # Enforce shape at trace-time; if impl returns wrong length, this will throw early.
                    mask = jnp.reshape(mask, (N_ACTIONS,))
                    return mask

                return branch

            branches.append(make_branch(cls, psize))

        return tuple(branches)

    # ------------------------------------------------------------------
    # Dispatch helpers (JAX-safe)
    # ------------------------------------------------------------------

    def _dispatch_applies(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        type_id: jnp.ndarray,
        params_P: jnp.ndarray,
    ) -> jnp.bool_:
        """Calls the correct atom_applies using lax.switch."""
        return jax.lax.switch(type_id, self._applies_branches, (state, params_P))

    def _dispatch_mask(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        type_id: jnp.ndarray,
        params_P: jnp.ndarray,
    ) -> jnp.ndarray:
        """Calls the correct atom_action_mask using lax.switch."""
        return jax.lax.switch(type_id, self._mask_branches, (state, params_P))

    # ------------------------------------------------------------------
    # BaseConventionVerifier API
    # ------------------------------------------------------------------

    def check_convention_applies(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        *,
        convention_index: jnp.ndarray,
        **kwargs: Any,
    ) -> jnp.bool_:
        convention_index = jnp.asarray(convention_index, dtype=jnp.int32)
        type_ids_J = self._atom_type_ids[convention_index]   # (J,)
        params_JP = self._atom_params[convention_index]      # (J, P)

        applies_J = jax.vmap(lambda t, p: self._dispatch_applies(state, t, p))(type_ids_J, params_JP)
        return jnp.any(applies_J)

    def get_conv_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        *,
        convention_index: jnp.ndarray,
        **kwargs: Any,
    ) -> jnp.ndarray:
        convention_index = jnp.asarray(convention_index, dtype=jnp.int32)
        type_ids_J = self._atom_type_ids[convention_index]   # (J,)
        params_JP = self._atom_params[convention_index]      # (J, P)

        masks_JA = jax.vmap(lambda t, p: self._dispatch_mask(state, t, p))(type_ids_J, params_JP)
        # masks_JA is guaranteed bool[J, N_ACTIONS] now.
        return jnp.any(masks_JA, axis=0)


