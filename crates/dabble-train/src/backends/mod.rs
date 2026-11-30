//! Compute implementations. Backend dependencies are selected explicitly at build time.

#[cfg(feature = "candle")]
pub mod candle;
