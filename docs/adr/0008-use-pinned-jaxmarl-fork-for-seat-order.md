---
status: accepted
---

# Use a Pinned JAXMARL Fork for Seat Order

The project pins `ravihammond/JaxMARL@hanabi-seat-order-v1` through `uv` because released JAXMARL does not yet provide the required Seat Order behavior. A pinned project-owned source prevents training, live layout resolution, and replay evidence from silently using incompatible seed semantics. The dependency should return to an upstream release or commit once upstream contains the contract.
