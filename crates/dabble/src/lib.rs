//! Composable post-training algorithms and model-execution backends.
//!
//! [`train`] defines learning rules independently of any tensor engine.
//! [`backends`] provides explicitly selected implementations for model computation.
//! Shared samples, trajectories, and policy contracts live in `dabble-types`.

pub mod backends;
pub mod train;
