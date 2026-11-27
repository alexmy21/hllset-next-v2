//! Low-level mutable HLLSet builder for the Lua DSL.
//!
//! The default DSL path is set-level: `hllset.inscribe({...})`. When an
//! application needs a different way of building an HLLSet — adding tokens
//! one by one, mixing `add_token` with custom logic — it scripts the
//! builder:
//!
//! ```lua
//! local b = hllset.builder()
//! hllset.add_token(b, "hello")
//! b:add_token("world")
//! local e = b:build()      -- LatticeElement
//! ```

use crate::lattice::LatticeElement;
use hllset_core::HLLSet;

/// Mutable HLLSet under construction (the Lua `hllset.builder()` handle).
///
/// This is the low-level counterpart of `hllset.inscribe`: each
/// [`add_token`](Self::add_token) is one inscription (seed 0), and
/// [`build`](Self::build) seals the result into a `LatticeElement`.
#[derive(Clone, Debug, Default)]
pub struct HllsetBuilder {
    hllset: HLLSet,
    tokens: usize,
}

impl HllsetBuilder {
    /// An empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Low-level single-token inscription (seed 0).
    pub fn add_token(&mut self, token: &[u8]) {
        self.hllset.add_token(token);
        self.tokens += 1;
    }

    /// Low-level bulk inscription (each token via [`add_token`](Self::add_token)).
    pub fn add_tokens<I, S>(&mut self, tokens: I)
    where
        I: IntoIterator<Item = S>,
        S: AsRef<[u8]>,
    {
        for token in tokens {
            self.add_token(token.as_ref());
        }
    }

    /// Seal the builder into an immutable `LatticeElement`.
    pub fn build(self) -> LatticeElement {
        LatticeElement::new(self.hllset)
    }

    /// Number of bits set so far.
    pub fn popcount(&self) -> u64 {
        self.hllset.popcount()
    }

    /// Number of tokens added so far.
    pub fn tokens(&self) -> usize {
        self.tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_add_token_and_build() {
        let mut b = HllsetBuilder::new();
        b.add_token(b"a");
        b.add_token(b"b");
        assert_eq!(b.tokens(), 2);
        let elem = b.build();
        assert!(elem.key().starts_with("h:"));
        assert!(elem.popcount() > 0);
    }

    #[test]
    fn builder_matches_inscribe() {
        let mut b = HllsetBuilder::new();
        b.add_tokens(["x", "y"]);
        let elem = b.build();
        let direct = LatticeElement::from_tokens(&["x", "y"]);
        assert_eq!(elem.key(), direct.key());
    }
}
