//! ClearVideo engine: camera -> enhancement (Vulkan pre-chain, NPU backbone + SVDLUT, Vulkan post-chain) ->
//! v4l2loopback "ClearVideo". The binary (`main.rs`) is the CLI over these modules.

pub mod clip;
pub mod config;
pub mod face;
pub mod hands;
pub mod look;
pub mod notify;
pub mod offline;
pub mod pipeline;
pub mod run;
pub mod signals;
pub mod spool;
pub mod state;
pub mod stats;
