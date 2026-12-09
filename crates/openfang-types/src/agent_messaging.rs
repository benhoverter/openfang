//! Agent-to-agent messaging switches (ANAI-307), installed from the
//! `[agent_messaging]` config section.
//!
//! The kernel installs the section once at boot via [`install`]; the runtime's
//! `agent_send` tool reads it through [`sync_agent_send_enabled`] without a
//! config handle. Unlike [`crate::async_reply`] this is not a `OnceLock`: the
//! switch is an operator escape hatch, so a config reload must be able to flip
//! it on a running daemon. Every [`install`] call overwrites the value.
//!
//! There is deliberately no env-var override: this is an operator policy
//! switch, and `config.toml` is the one place it is set.

use std::sync::atomic::{AtomicBool, Ordering};

/// Refusal returned by `agent_send` when the operator has turned sync sends
/// off. Shared so tests match on it rather than on copied text.
pub const SYNC_SEND_DISABLED_REFUSAL: &str = "agent_send is disabled: the operator turned off \
     synchronous agent messages ([agent_messaging] sync_agent_send_enabled = false). \
     Nothing was sent. Use agent_send_async instead: it queues the message, your turn \
     continues, and the reply arrives in a later turn.";

/// Compiled default is "on", so an uninstalled process (tests, tools that
/// never boot a kernel) keeps today's behaviour.
static ENABLED: AtomicBool = AtomicBool::new(true);

/// Install the operator's `sync_agent_send_enabled` value. Called at kernel
/// boot and again on config hot-reload; the latest call wins. Returns the
/// value it replaced, so the reload log can show old -> new.
pub fn install(sync_agent_send_enabled: bool) -> bool {
    ENABLED.swap(sync_agent_send_enabled, Ordering::Relaxed)
}

/// Whether the synchronous `agent_send` tool may run.
pub fn sync_agent_send_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test owns the global so parallel tests can't race on it. Nothing
    /// else in this crate's test binary calls `install`, so it starts at the
    /// compiled default, "on". A reload must be able to flip it both ways.
    #[test]
    fn defaults_on_and_reinstall_flips_both_ways() {
        assert!(sync_agent_send_enabled());
        assert!(install(false), "install returns the replaced value");
        assert!(!sync_agent_send_enabled(), "off must take effect");
        assert!(!install(true), "install returns the replaced value");
        assert!(
            sync_agent_send_enabled(),
            "a later install must turn it back on"
        );
    }
}
