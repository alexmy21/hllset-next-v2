# hllset-next-v2 — the HLLSet algebra line (gen2)

The foundation of the `fractal_manifold_gen2` collection. This project is the
reference implementation of the HLLSet algebra recorded in
[`ewm-cortex-fpga-v2/docs/ALGEBRAIC_FOUNDATION.md`](../../ewm-cortex-fpga-v2/docs/ALGEBRAIC_FOUNDATION.md)
and consolidated, with the working rules and implementation details, in
[`_DOCS/dev/HLLSET_DEVELOPER_GUIDE.md`](_DOCS/dev/HLLSET_DEVELOPER_GUIDE.md):
two spaces, one hinge (`BitAddress`), one LUT
lattice, two morphisms with contracts, the Noether context, and derived ranks —
all Rust, `cargo` only, no Go/Python/ROS 2/Redis.

## Architecture

> **Foundation moved (2026-09-10).** The six foundation crates
> (`hllset-contracts`, `hllset-core`, `hllset-lut`, `hllset-morphisms`,
> `hllset-cid`, `hllset-storage`) now live in
> [`../ewm-state-machine`](../ewm-state-machine) — the state-centric home.
> This workspace keeps the tooling crates (DSL, Forth, CLI, bridge, context,
> ranks), the docs, and the notebooks, and consumes the foundation by path.

```text
hllset-next-v2/
├── Cargo.toml                 # Workspace manifest (tooling crates)
├── crates/
│   ├── hllset-context/        # The Noether context: S(t) generators, D/R/N, tropical FollowMatrix
│   ├── hllset-ranks/          # Five-level rank algebra: TF stored, rank derived (F→G→H→K→L)
│   ├── hllset-dsl/            # Lua VM bindings, tokenizer, LatticeElement, storage API
│   ├── hllset-forth/          # Forth frontend: source → AST → Lua
│   ├── hllset-bridge/         # 3-gram fingerprinting bridge (n-gram ingest helpers)
│   └── hllset-cli/            # CLI: Lua -e, Forth --forth, REPL
├── _DOCS/
│   ├── dev/                   # Design and governance documents
│   └── notebooks/             # 6 gen2 notebooks (Rust kernel, executed green)
└── README.md
```

The foundation crates moved to `../ewm-state-machine/crates/`:
`hllset-contracts` (soldered invariants), `hllset-core` (the state
representation), `hllset-lut` (the LUT lattice), `hllset-morphisms` (the two
morphisms + the default `api`), `hllset-cid` (embedded SHA-1 CIDs), and
`hllset-storage` (memory + sled).

Dropped from the legacy line (kept in the frozen `fractal_manifold/` tree):
`hllset-mesh` (no coordination needed), `hllset-materialize` (the morphism lives
in `hllset-morphisms`), `hllset-storage-redis`, `hllset-duckdb`,
`hllset-temporal`.

## Quick Start

```bash
# Build
cargo build

# Lua evaluation
cargo run -- -e 'return #hllset.tokenize("hello world")'

# Forth DSL
cargo run -- --forth '"neural" "network" 2 INSCRIBE KEY'

# Interactive REPL
cargo run -- --repl
```

## Direct interface (no DSL)

The DSL is the default surface for custom HLLSet building, but when nothing
special is needed the two morphisms are directly callable from application
code:

```rust
use hllset_morphisms::{ingest, ingest_key, materialize, materialize_no_order};

// Default ingest: 1 start pad + 2 end pads, 1-/2-/3-gram encoding.
// The default return is the SHA1 of the new HLLSet (projection G1∪G2∪G3);
// the side effects preserve the work: token LUTs + hllsetLUT.
let ing = ingest(["the", "cat", "sat"]);
assert!(ing.key.starts_with("h:"));
assert_eq!(ing.hllset_lut.len(), 3);          // one channel HLLSet per gram
assert_eq!(ingest_key(["the", "cat", "sat"]), ing.key);

// Default materialize: LUT-first, restored in the original order.
let ordered = materialize(&ing);
assert_eq!(ordered, vec![b"the".to_vec(), b"cat".to_vec(), b"sat".to_vec()]);

// no_order: the plain restored set.
let set = materialize_no_order(&ing);
```

For a different HLLSet building recipe, script the DSL instead and use the
low-level builder:

```lua
local b = hllset.builder()
hllset.add_token(b, "hello")
b:add_token("world")
local e = b:build()
```

## Test Suite

```bash
cargo test --workspace
# 245 tests, 0 failures (12 crates)
```

## Notebooks

Six notebooks, aligned with the gen2 architecture, all executed green in the
Rust (evcxr) Jupyter kernel. The legacy 14-notebook set is discharged with the
frozen line.

| # | Notebook | Description |
| --- | ---------- | ------------- |
| 01 | `hllset_algebra` | The hinge, LUT lattice, ingest/materialize, Noether context, ranks, finest symmetry |
| 02 | `tokenizer_materialization` | App-dev guide to the direct interface (`hllset-morphisms::api`): padded n-gram ingest, ordered / `no_order` materialize, and both escape hatches |
| 03 | `hllset_core` | IICA laws, content keys (o:/h:), sub-lattice collapse, serialization, atoms, cardinality |
| 04 | `lua_dsl_and_forth` | Lua DSL (inscribe, operators, store/load) + Forth parse→lower→run |
| 05 | `noether_context_tree` | S(t) generators, D/R/N invariants, tropical follow matrix, atom tree = same element |
| 06 | `embedded_storage_cid` | Embedded CID + SledStorage: the default IPFS substitute |

## Key Features (gen2)

- **Contracts first.** `hllset-contracts` holds the soldered invariants —
  `PROTOCOL_VERSION`, `CONTRACT_VERSION`, Murmur3/sha1, `BitAddress` (the
  structural hinge), and both token encodings (`tid{n}`, 4-byte LE).
- **IICA core.** `hllset-core`: bitmap over `B` = 1024×32, union/intersection/
  difference, popcount vs Horvitz–Thompson cardinality, serialization,
  content keys (`h:`, `o:`, …).
- **The LUT lattice.** `hllset-lut`: every named LUT is a labeled node of
  `2^T`; `K_i` (the fiber of bit address `i`) is first-class; `AtomTree` is
  the sparse Merkle tree over `B` and `HLLSet(LUT) = HLLSet(MerkleTree)`.
- **The two morphisms.** `hllset-morphisms`: ingest is complete and
  single-touch (3 seeded hashes → atoms + LUT fibers + TF, in-module);
  materialize is LUT-first with TF consulted only for collided bits.
- **The Noether context.** `hllset-context`: `S(t)` as a lattice element with
  declared generators, `H(t) = (S(t), H(t-1), D, R, N)` with invariants, and
  the tropical follow matrix (max/+, grow-only, projection to `V(H)`).
- **Derived ranks.** `hllset-ranks`: five levels `F(TF) → G(bit) →
  H(register) → K(HLLSet) → L(compound)`, all `u64`; TF stored, rank never
  stored.
- **DSL & tooling.** Lua runtime, Forth frontend, REPL — pure algebra,
  no materialization baked in.
- **Embedded storage.** `hllset-storage`: `MemoryStorage` for dev/testing and
  `SledStorage` as the embedded default — sled + `hllset-cid` (SHA-1 CIDs).
  No external daemon, no `ipfrs-core` path, nothing outside the collection.

## Collection roadmap

1. **hllset-next-v2** (this project) — the algebra foundation. ✅ Refactor
   complete.
2. **hllset-fpga-simulator-v2** — consume the updated foundation.
3. **ewm-fpga-bridge-v2** — consume the updated foundation.
4. **ewm-cortex-fpga-v2** — structural/persistence layer on top.

## Key Changes from the Legacy Line

| Aspect | Legacy | gen2 |
| -------- | ---------------------- | ------------------- |
| Materialization | 4 strategies + engine trait + registry | one morphism: LUT-first, TF for ambiguity |
| LUT | ad-hoc tables (TokenLUT/CatalogLUT/…) | labeled nodes of `2^T`, fibers `K_i` |
| Ranks | traits + Fisher + masks + derivatives | five pure projections over TF + fibers |
| Context | conversation crate (prompts, De Bruijn) | Noether context + tropical follow matrix |
| Messaging | mesh bus (tokio) | none — no coordination needed |
| Storage | Memory / Redis / DuckDB / ipfrs-core path | Memory + `SledStorage` with embedded `hllset-cid` |
| Notebooks | 14 legacy | 5 gen2, executed green |
| Tests | 291 (13 crates) | 245 (12 crates) |
