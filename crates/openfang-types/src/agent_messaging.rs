//! Agent-to-agent messaging switches (ANAI-307), installed from the
//! `[agent_messaging]` config section.
//!
//! The kernel installs the section once at boot via [`install`]; the runtime's
//! `agent_send` tool reads it through [`sync_agent_send_enabled`] without a
//! config handle. Same first-writer-wins pattern as [`crate::async_reply`].
//!
//! There is deliberately no env-var override: this is an operator policy
//! switch, and `config.toml` is the one place it is set.

/// Refusal returned by `agent_send` when the operator has turned sync sends
/// off. Shared so tests match on it rather than on copied text.
pub const SYNC_SEND_DISABLED_REFUSAL: &str = "agent_send is disabled: the operator turned off \
     synchronous agent messages ([agent_messaging] sync_agent_send_enabled = false). \
     Nothing was sent. Use agent_send_async instead: it queues the message, your turn \
     continues, and the reply arrives in a later turn.";

static INSTALLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Install the operator's `sync_agent_send_enabled` value. First writer wins;
/// later calls are ignored (the kernel installs exactly once at boot).
pub fn install(sync_agent_send_enabled: bool) {
    let _ = INSTALLED.set(sync_agent_send_enabled);
}

/// Whether the synchronous `agent_send` tool may run.
///
/// Installed `[agent_messaging]` config > compiled default (`true`).
pub fn sync_agent_send_enabled() -> bool {
    INSTALLED.get().copied().unwrap_or(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `INSTALLED` is never set in this crate's test binary (only the kernel
    /// installs it), so the resolver must fall through to "on".
    #[test]
    fn uninstalled_defaults_to_enabled() {
        assert!(sync_agent_send_enabled());
    }
}
