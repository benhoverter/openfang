//! Cross-agent wake provenance: the call-chain contract carried in a wake
//! task's payload.
//!
//! Nothing in the runtime tracks cross-agent call lineage today. The intra-loop
//! `LoopGuard` (openfang-runtime/src/loop_guard.rs) catches same-tool spam and
//! ping-pong *within a single loop*, but it is rebuilt fresh per loop and is
//! therefore blind to cross-agent `A -> B -> A -> B` wake cycles (ANAI-100
//! spike).
//!
//! [`WakeLineage`] is the payload-carried contract that closes that gap. It is
//! the single source of truth for three security requirements on the
//! `agent_send_async` wake substrate:
//!
//! * **Cycle detection (req 4):** a wake whose target already appears in the
//!   chain is a cycle and must be refused — see [`WakeLineage::would_cycle`].
//! * **Depth bound (req 9):** depth is `agents.len()` — **one** counter, derived
//!   from the chain, never a second free-running integer that can disagree.
//!   The lineage-stamping entrypoint seeds depth from here so a raw wake cannot
//!   reset the guard every hop. See [`WakeLineage::depth`] /
//!   [`WakeLineage::exceeds_depth`].
//! * **Per-tree budget (req 10):** the **root** (`agents[0]`) pays for the whole
//!   subtree. A per-caller cap keyed on `created_by` is reset every hop
//!   (`created_by` is fresh each wake), so N-per-hop silently chains to N^k
//!   "legal" wakes. Keying the budget on [`WakeLineage::root`] defeats that.
//!
//! ## Enforcement status — READ THIS
//!
//! All three properties are now enforced cross-hop:
//!
//! * **req 4 (cycle) & req 9 (depth):** enforced across agents since ANAI-110.
//!   `run_woken_agent_loop` scopes the inbound lineage into a task-local that
//!   `tool_agent_send_async` reads (`resolve_wake_base_lineage`), so a wake
//!   extends the REAL `root -> ... -> this` chain instead of re-rooting at the
//!   sender each hop. A multi-hop ring `A -> B -> A` is caught and depth accrues
//!   across agents (5th hop trips [`DEFAULT_MAX_WAKE_DEPTH`]).
//!   Subprocess agents call tools on the bridge-IPC task, which never sees that
//!   task-local; since ANAI-308 the kernel also publishes the lineage in a
//!   per-turn registry (`KernelHandle::wake_lineage`), and a lookup that can't
//!   be trusted refuses the send rather than re-rooting.
//! * **req 10 (per-tree budget):** implemented since ANAI-111. The producer
//!   charges each wake to its [`WakeLineage::root`] via a per-root sliding-window
//!   budget (`wake_tree_admit` in openfang-runtime/src/tool_runner.rs), which
//!   catches fan-out amplification that cycle/depth cannot. A coarse
//!   process-global ceiling (`wake_emit_admit`) is retained on top as a
//!   fleet-wide aggregate backstop. Both are tunable via the `[agent_wake]`
//!   config section (see [`crate::agent_wake`]).
//!
//! Both gates apply to **originations only**. Terminal replies — whether an
//! agent's `agent_reply_async` or a daemon-synthesized close (ANAI-198/199) —
//! are ungated by design (ANAI-200): each is 1:1 with a wake already charged
//! and grants no further reply-right, so it cannot amplify, while gating it
//! would break the reply guarantee precisely when the fleet is busy.
//!
//! Origin turns (channel / cron / API — no inbound lineage) root the chain at
//! the sender, so only self-wake is a cycle for them; that is correct, not a
//! gap — such a turn has no ancestry to inherit.
//!
//! The chain is ordered **root -> ... -> current**: `agents[0]` began the chain
//! and the last element is the agent that emitted the current wake.

use serde::{Deserialize, Serialize};

use crate::turn::TurnTrigger;

/// Default maximum wake-chain depth before a wake is refused (ANAI security
/// default). Enforced against [`WakeLineage::depth`] at the wake entrypoint.
pub const DEFAULT_MAX_WAKE_DEPTH: usize = 5;

/// ANAI-217: grace added to a wake's OWN stated deadline before the periodic
/// stale sweep is willing to reap it.
///
/// A wake that carries an ANAI-201 deadline tells the reaper exactly how long
/// it was ever supposed to run, which is a far better-founded bound than the
/// flat `stale_wake_secs` cutoff (default 1h) the sweep must otherwise apply to
/// rows of unknown intended duration. The grace covers the gap between "the
/// deadline elapsed" and "the in-process timeout would have fired and closed
/// the correlation itself": if the dispatcher is alive, it aborts the turn at
/// the deadline and completes the row, so a row still `in_progress` this far
/// past its own bound has no live dispatcher.
///
/// Sized to be unmistakable rather than tight — the cost of waiting is one more
/// sweep interval, the cost of reaping a live loop is a bogus failure stamped
/// on work that was about to succeed.
pub const REAP_DEADLINE_GRACE_SECS: u64 = 120;

/// Reserved task-queue title/`task_type` prefix that marks a queued task as an
/// `agent_send_async` wake. Single source of truth shared by three sites:
///
/// * the **producer** (`agent_send_async` tool) stamps the task title with it,
/// * the **wake-consumer** claims only tasks bearing it (`task_claim_wake`), and
/// * ordinary `task_claim` **excludes** it, so a wake never gets pulled as a
///   regular collaboration task (and a regular task never runs as a wake).
///
/// Keeping the literal here means a future rename can't silently desync the
/// producer from the consumer.
pub const WAKE_TASK_PREFIX: &str = "wake:";

/// The ordered cross-agent call chain for a wake, carried in the task payload.
///
/// Stored root-first: `agents[0]` is the lineage root, the last element is the
/// most recent caller. An empty chain denotes "no wake ancestry yet" (the
/// origin turn that will *begin* a chain when it dispatches).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WakeLineage {
    /// Stable agent-id strings, ordered root -> ... -> current caller.
    agents: Vec<String>,
}

impl WakeLineage {
    /// An empty lineage (no wake ancestry). The origin turn dispatching its
    /// first wake starts from here.
    pub fn empty() -> Self {
        Self { agents: Vec::new() }
    }

    /// Begin a chain rooted at `root` (the agent that started the wake tree).
    pub fn root_at(root: impl Into<String>) -> Self {
        Self {
            agents: vec![root.into()],
        }
    }

    /// Build directly from an ordered (root-first) agent-id list.
    pub fn from_agents(agents: Vec<String>) -> Self {
        Self { agents }
    }

    /// The lineage root — the agent that began the chain. Per-tree budget keys
    /// on this (req 10). `None` only for an empty lineage.
    pub fn root(&self) -> Option<&str> {
        self.agents.first().map(String::as_str)
    }

    /// The most recent caller (the agent that emitted the current wake).
    pub fn current(&self) -> Option<&str> {
        self.agents.last().map(String::as_str)
    }

    /// Chain depth — the single source of truth for the depth bound (req 9).
    pub fn depth(&self) -> usize {
        self.agents.len()
    }

    /// True when the chain is empty (no wake ancestry).
    pub fn is_empty(&self) -> bool {
        self.agents.is_empty()
    }

    /// The ordered (root-first) chain.
    pub fn as_slice(&self) -> &[String] {
        &self.agents
    }

    /// True when `agent` already appears anywhere in the chain. Used both for
    /// cycle detection and to answer "is this agent an ancestor of itself?".
    pub fn contains(&self, agent: &str) -> bool {
        self.agents.iter().any(|a| a == agent)
    }

    /// True when extending the chain to `next` would form a cycle
    /// (`A -> B -> A`). The wake entrypoint must refuse such a wake (req 4).
    pub fn would_cycle(&self, next: &str) -> bool {
        self.contains(next)
    }

    /// True when the chain depth is at or beyond `max` — i.e. a further wake
    /// would exceed the bound. Compared against [`Self::depth`] (req 9).
    pub fn exceeds_depth(&self, max: usize) -> bool {
        self.agents.len() >= max
    }

    /// Return a new lineage extended by `next`, leaving `self` untouched.
    ///
    /// Callers that must not introduce a cycle should gate on
    /// [`Self::would_cycle`] first; this method does **not** itself refuse a
    /// repeat — it is the pure mechanism, the entrypoint owns the policy.
    pub fn extended(&self, next: impl Into<String>) -> Self {
        let mut agents = self.agents.clone();
        agents.push(next.into());
        Self { agents }
    }
}

/// The full payload carried in an `agent_send_async` wake task.
///
/// This is the structured wrapper that serializes into the task-queue payload
/// BLOB (the opaque `payload: &[u8]` carrier at the `task_post` surface). The
/// wake-consumer decodes it with [`WakeEnvelope::from_payload`], reconstructs
/// the [`TurnTrigger`], and re-enters the kernel send funnel.
///
/// The `trigger` is carried as a typed [`TurnTrigger`] rather than a bare
/// string: serde round-trips the enum in its `snake_case` form as part of the
/// one JSON blob, so the consumer recovers the typed provenance directly — no
/// separate label-to-variant parse, and therefore no second source of truth to
/// drift from the enum definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WakeEnvelope {
    /// Agent-id of the wake target (the agent whose loop will run).
    pub target: String,
    /// Agent-id of the sender dispatching this wake.
    pub sender: String,
    /// The message content delivered to `target`.
    pub message: String,
    /// Cross-agent call lineage — the single source of truth for cycle
    /// detection (req 4), depth bound (req 9), and per-tree budget (req 10).
    /// Threaded cross-hop since ANAI-110, so all three enforce against real
    /// ancestry (see the module-level "Enforcement status" note); the per-tree
    /// budget keys on [`WakeLineage::root`] (ANAI-111).
    pub lineage: WakeLineage,
    /// Provenance to stamp on the woken turn. For timer/reconciliation wakes
    /// this is [`TurnTrigger::Cron`]; for genuine delegated peer content it is
    /// [`TurnTrigger::AgentCall`]. Never [`TurnTrigger::Heartbeat`] — that would
    /// make the woken turn eligible for the capture-drop predicate.
    pub trigger: TurnTrigger,
    /// Optional originating route (e.g. channel id) for replies/approval
    /// prompts raised by the woken agent. `None` means a prompt raised mid-wake
    /// has nowhere to route back — a documented latent gap, not an error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    /// True when this wake is a **terminal reply** produced by `agent_reply_async`
    /// (ANAI-122), i.e. leg 3 of the four-step round-trip (fleet -> origin).
    ///
    /// A reply is the *completion* of a correlation, not an origination: the
    /// wake-consumer mints **no** reply-right (kernel `reply_rights` registry,
    /// ANAI-122) for a turn woken by a reply, so origin's leg-4 turn cannot
    /// reply-bounce back into the tree —
    /// it can only surface (leg 4, `channel_send`) or do fresh work. That one
    /// bit is the structural guarantee that replaces the cycle guard on the
    /// terminal edge (the reply targets an ancestor, which `would_cycle` would
    /// otherwise refuse — see ANAI-122 spike). Omitted on the wire when false,
    /// so every pre-ANAI-122 wake decodes back to a non-reply unchanged.
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_reply: bool,
    /// Optional surfacing route for the terminal reply (ANAI-123/124).
    ///
    /// When an origin dispatches `agent_send_async` with `surface_to`, this
    /// value rides the WHOLE round-trip: on the outbound leg (1->2) it is baked
    /// into the callee's one-shot reply-right token; on the reply leg (3->4)
    /// `agent_reply_async` copies it back onto the reply envelope; and on
    /// origin's leg-4 woken turn the wake-consumer emits exactly one
    /// `channel_send(surface_to, reply_text)` so the delegated answer reaches a
    /// human channel instead of dying in origin's silent woken turn (the
    /// 2026-07-04 live-test failure this closes).
    ///
    /// Encoded as `"<channel>:<recipient>"` (e.g.
    /// `"discord:1086446153098342510"`) — the same (adapter, recipient) pair
    /// the `channel_send` tool takes. `None` means "no surfacing"; the reply
    /// still reaches origin as a woken turn, it just is not auto-posted.
    /// Omitted on the wire when absent, so a pre-ANAI-123 wake decodes back to
    /// no-surfacing unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_to: Option<String>,
    /// ANAI-199: *how* this reply came to exist. Meaningful only when
    /// [`Self::is_reply`] is set; ignored (and omitted on the wire) otherwise.
    ///
    /// The initiator's leg-4 turn must be able to tell a real answer from a
    /// kernel-synthesized stand-in, because the two demand different behaviour:
    /// an [`ReplyKind::Explicit`] reply is the callee's considered answer, while
    /// a synthetic one reports that the correlation was closed WITHOUT one. An
    /// orchestrator that cannot distinguish them treats "the target never ran"
    /// as a contract-satisfying result — precisely the silent-failure class this
    /// stack exists to close.
    ///
    /// Defaults to [`ReplyKind::Explicit`] and is skipped on the wire in that
    /// case, so every pre-ANAI-199 payload decodes back unchanged.
    #[serde(default, skip_serializing_if = "ReplyKind::is_explicit")]
    pub reply_kind: ReplyKind,
    /// ANAI-201: the sender's deadline for this correlation, in seconds,
    /// already clamped into the operator's configured band at
    /// `agent_send_async` time.
    ///
    /// This is what upgrades the reply *debt* (ANAI-196) from an eventual
    /// guarantee to a bounded one. ANAI-198/199/200 discharge the debt on every
    /// path where kernel code still runs at the end of the callee's turn; a
    /// wedged subprocess or a hung model call runs no such code, so without a
    /// deadline the debt is simply never paid. The wake-consumer races the
    /// callee's whole turn against this value and, on elapse, ABORTS the turn
    /// and mints a [`ReplyKind::Timeout`] reply.
    ///
    /// ## Why the value is stamped here rather than resolved at enforcement
    ///
    /// Clamping happens once, at send, and the result is written into this
    /// durable payload — so the queue row is the single source of truth for
    /// this correlation's deadline. Re-deriving the clamp at enforcement time
    /// would let an operator's `config.toml` edit silently move the deadline of
    /// an already-dispatched send, changing a contract out from under the
    /// orchestrator that set it, with no signal.
    ///
    /// `None` means "this payload predates ANAI-201" — a wake enqueued by an
    /// older daemon and still in the queue across the upgrade. Such a wake
    /// falls back to the configured default at dispatch (see
    /// [`Self::timeout`]), so the guarantee covers it too rather than leaving
    /// a cohort of unbounded stragglers. Omitted on the wire when absent, so
    /// every pre-ANAI-201 payload round-trips byte-identically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    /// ANAI-201: what the sender actually ASKED for, before clamping — recorded
    /// only when the clamp changed the value, so the common (in-band) case
    /// stays absent on the wire.
    ///
    /// Two jobs. First, the `Timeout` reply can tell an orchestrator that its
    /// 30-second estimate was raised to the 60-second floor, instead of leaving
    /// it to conclude the deadline it set was the deadline enforced. Second,
    /// requested-vs-enforced accumulates across the fleet as the empirical
    /// distribution we currently lack — the very data the `[async_reply]` knobs
    /// exist to be tuned from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_timeout_secs: Option<u64>,
    /// ANAI-307 P0: id of the whole conversation this wake belongs to.
    ///
    /// Minted once, when an agent with no inbound chain (a channel, cron or
    /// API turn) sends its first `agent_send_async`. Every later wake in that
    /// tree inherits it: nested sends copy it from the woken turn, and replies
    /// (explicit or kernel-synthesized) copy it from the request they answer.
    /// So one search on this id returns every request and reply in the chain.
    ///
    /// A label for tracing, never an authority: no check may grant or refuse
    /// anything on its value. `None` means the payload predates ANAI-307.
    /// Omitted on the wire when absent, so older payloads decode unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_id: Option<String>,
    /// ANAI-307 P0: id of one request-and-reply exchange between two agents.
    ///
    /// Minted fresh by every `agent_send_async`; the reply to that request
    /// (explicit or synthesized) carries the same value back. Same rules as
    /// [`Self::chain_id`]: tracing only, absent on older payloads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<String>,
}

impl WakeEnvelope {
    /// The enforced deadline for this correlation.
    ///
    /// Falls back to the configured default when [`Self::timeout_secs`] is
    /// absent, which happens only for a payload enqueued before ANAI-201 and
    /// claimed after the upgrade. Falling back (rather than treating `None` as
    /// "unbounded") means the guarantee applies to that cohort too; an
    /// unbounded straggler is exactly the failure this leg exists to remove.
    pub fn timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(
            self.timeout_secs
                .unwrap_or_else(crate::async_reply::default_timeout_secs),
        )
    }

    /// The exact prompt text a woken turn sees — obligation preamble included.
    ///
    /// ## Why this exists (ANAI-209, failure class A)
    ///
    /// Every other leg of the reply guarantee is *recovery*: ANAI-198 auto-closes
    /// on the callee's final text, ANAI-199 synthesizes on error, ANAI-201 mints a
    /// `Timeout` on elapse. All three pay the sender SOMETHING, but only
    /// [`ReplyKind::Explicit`] is an actual answer — the rest hand the initiator a
    /// body labelled "evidence, not a reply". Observed live on 2026-08-23: the
    /// callee ran a full, correct turn and simply never called
    /// `agent_reply_async`, because nothing in its prompt told it that it owed one.
    ///
    /// The kernel already knows the debt exists at wake time (it mints the
    /// reply-right in the same critical section). This states it. It is a prompt
    /// change, not a mechanism change: the recovery legs stay exactly as they are,
    /// this only makes them rarer.
    ///
    /// Returns [`Self::message`] verbatim for a **reply** wake ([`Self::is_reply`]):
    /// leg-4 turns are minted NO reply-right, so a directive there would instruct
    /// the initiator to call a tool that is guaranteed to fail closed.
    ///
    /// `correlation` is the wake task id — the same value the kernel keys the
    /// reply-right by, and the one that appears in every synthesized close.
    pub fn turn_prompt(&self, correlation: &str) -> String {
        if self.is_reply {
            return self.message.clone();
        }
        let sender = &self.sender;
        let secs = self.timeout().as_secs();
        format!(
            "[kernel] You were woken by an async request from '{sender}' (correlation \
             {correlation}). You owe that sender exactly one reply.\n\n\
             You MUST end this turn by calling `agent_reply_async` with your answer. It \
             takes no target — the reply is routed back to '{sender}' automatically, and \
             it is available on this turn even if it is not in your usual tool list.\n\n\
             Do the work first; the reply is your RESULT and goes last. It is one-shot, \
             and no later turn wakes you to finish. Do not reply with an acknowledgement \
             or a plan (\"starting now\", \"I'll send it when done\"): that spends your only \
             reply and '{sender}' never hears the result. If the request says \"no reply \
             needed\" or \"reply when done\", that does not cancel the debt. If you take \
             the work on, finish it this turn, then reply with what you did. If you cannot \
             or should not finish it (time, a decision a human must make, a refusal), \
             reply with what is done, what is left, and why. Leave time to reply before \
             the {secs}s deadline; a turn cut off at the deadline loses its answer.\n\n\
             `channel_send` does NOT discharge this: it posts to a human channel and \
             never reaches '{sender}'. Use it only if you also have something to say to \
             a human — it is never a substitute for the reply.\n\n\
             You have {secs}s. If you end the turn without calling it, the kernel closes \
             the correlation on your behalf and '{sender}' receives your turn text \
             labelled as evidence rather than as an answer — a strictly worse outcome \
             than replying.\n\n\
             If you CANNOT do what was asked — missing tool, missing permission, \
             ambiguous request — call `agent_reply_async` and say exactly that. A refusal \
             is a valid answer. Silence is not.\n\n\
             --- request from '{sender}' ---\n{}",
            self.message
        )
    }
}

/// Provenance of a terminal reply (ANAI-199): who produced it, and therefore
/// how much it can be trusted to mean.
///
/// Only [`ReplyKind::Explicit`] is produced by an agent. Every other variant is
/// minted by the daemon to discharge an outstanding reply debt the callee did
/// not (or could not) pay itself, so that `agent_send_async` has a reply
/// guarantee rather than a reply *hope*.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplyKind {
    /// The callee called `agent_reply_async` itself. The body is its answer.
    #[default]
    Explicit,
    /// The callee's turn ended without ever calling `agent_reply_async`; the
    /// daemon closed the correlation using the turn's final text (ANAI-198).
    AutoClose,
    /// The wake never produced an answer — undeliverable, refused before
    /// dispatch, or the agent loop errored mid-turn (ANAI-199). The body says
    /// which, and whether side effects may exist.
    Error,
    /// The sender's deadline elapsed and the callee's turn was aborted
    /// (ANAI-201). Side effects up to the abort point may exist.
    Timeout,
}

impl ReplyKind {
    /// serde `skip_serializing_if` predicate — see [`WakeEnvelope::reply_kind`].
    pub fn is_explicit(&self) -> bool {
        matches!(self, Self::Explicit)
    }

    /// True for every daemon-minted kind, i.e. "no agent authored this body".
    /// The bit an initiator should branch on before treating a reply as work
    /// product.
    pub fn is_synthetic(&self) -> bool {
        !self.is_explicit()
    }

    /// Stable lowercase label for logs, audit lines, and the prompt-visible
    /// header on a synthesized reply.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::AutoClose => "auto_close",
            Self::Error => "error",
            Self::Timeout => "timeout",
        }
    }
}

/// serde `skip_serializing_if` predicate: skip a `bool` field when it is false,
/// so the flag is absent on the wire unless explicitly set (keeps the common
/// non-reply wake payload byte-identical to the pre-ANAI-122 shape).
fn is_false(b: &bool) -> bool {
    !*b
}

impl WakeEnvelope {
    /// Serialize to the opaque payload BLOB stored at the `task_post` surface.
    pub fn to_payload(&self) -> Result<Vec<u8>, serde_json::Error> {
        serde_json::to_vec(self)
    }

    /// Decode an envelope from a task payload BLOB.
    pub fn from_payload(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        serde_json::from_slice(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_has_no_root_or_depth() {
        let l = WakeLineage::empty();
        assert!(l.is_empty());
        assert_eq!(l.depth(), 0);
        assert_eq!(l.root(), None);
        assert_eq!(l.current(), None);
    }

    #[test]
    fn root_at_seeds_single_element_chain() {
        let l = WakeLineage::root_at("orchestrator");
        assert_eq!(l.depth(), 1);
        assert_eq!(l.root(), Some("orchestrator"));
        assert_eq!(l.current(), Some("orchestrator"));
    }

    #[test]
    fn extended_is_immutable_and_root_is_stable() {
        let root = WakeLineage::root_at("orchestrator");
        let hop1 = root.extended("worker-a");
        let hop2 = hop1.extended("worker-b");

        // original untouched
        assert_eq!(root.depth(), 1);
        // root stays the budget owner across every hop (req 10)
        assert_eq!(hop2.root(), Some("orchestrator"));
        assert_eq!(hop2.current(), Some("worker-b"));
        assert_eq!(hop2.depth(), 3);
        assert_eq!(hop2.as_slice(), &["orchestrator", "worker-a", "worker-b"]);
    }

    #[test]
    fn cycle_detection_catches_repeat_target() {
        let chain = WakeLineage::root_at("a").extended("b");
        // A -> B -> A is a cycle
        assert!(chain.would_cycle("a"));
        assert!(chain.would_cycle("b"));
        // A -> B -> C is fine
        assert!(!chain.would_cycle("c"));
    }

    #[test]
    fn depth_bound_is_inclusive_at_max() {
        let chain = WakeLineage::from_agents(
            vec!["a", "b", "c", "d", "e"]
                .into_iter()
                .map(String::from)
                .collect(),
        );
        assert_eq!(chain.depth(), DEFAULT_MAX_WAKE_DEPTH);
        // at the bound, a further wake must be refused
        assert!(chain.exceeds_depth(DEFAULT_MAX_WAKE_DEPTH));
        // one shorter is still under the bound
        let shorter = WakeLineage::from_agents(
            vec!["a", "b", "c", "d"]
                .into_iter()
                .map(String::from)
                .collect(),
        );
        assert!(!shorter.exceeds_depth(DEFAULT_MAX_WAKE_DEPTH));
    }

    #[test]
    fn round_trips_through_json() {
        let chain = WakeLineage::root_at("a").extended("b").extended("c");
        let json = serde_json::to_string(&chain).unwrap();
        let back: WakeLineage = serde_json::from_str(&json).unwrap();
        assert_eq!(chain, back);
    }

    #[test]
    fn envelope_round_trips_through_payload() {
        let env = WakeEnvelope {
            target: "worker-b".into(),
            sender: "orchestrator".into(),
            message: "do the thing — with an em dash \u{2014} inside".into(),
            lineage: WakeLineage::root_at("orchestrator").extended("worker-a"),
            trigger: TurnTrigger::AgentCall,
            origin: Some("channel:1086446153098342510".into()),
            is_reply: false,
            surface_to: None,
            reply_kind: ReplyKind::default(),
            timeout_secs: Some(600),
            requested_timeout_secs: None,
            chain_id: None,
            thread_id: None,
        };
        let payload = env.to_payload().unwrap();
        let back = WakeEnvelope::from_payload(&payload).unwrap();
        assert_eq!(env, back);
        // typed trigger survives the round trip — no label-to-variant parse.
        assert_eq!(back.trigger, TurnTrigger::AgentCall);
        assert_eq!(back.lineage.root(), Some("orchestrator"));
        assert_eq!(back.lineage.current(), Some("worker-a"));
        // ANAI-201: the deadline survives the payload round trip. It has to —
        // the queue row is the single source of truth for this correlation's
        // deadline, and a value that did not survive serialization would be
        // silently replaced by the configured default at dispatch.
        assert_eq!(back.timeout(), std::time::Duration::from_secs(600));
    }

    #[test]
    fn envelope_origin_is_optional_and_omitted_when_none() {
        let env = WakeEnvelope {
            target: "worker-b".into(),
            sender: "orchestrator".into(),
            message: "tick".into(),
            lineage: WakeLineage::empty(),
            trigger: TurnTrigger::Cron,
            origin: None,
            is_reply: false,
            surface_to: None,
            reply_kind: ReplyKind::default(),
            timeout_secs: None,
            requested_timeout_secs: None,
            chain_id: None,
            thread_id: None,
        };
        let json = serde_json::to_string(&env).unwrap();
        // origin is skipped on the wire when absent...
        assert!(
            !json.contains("origin"),
            "None origin must be omitted: {json}"
        );
        // is_reply is likewise skipped when false — the default wake shape.
        assert!(
            !json.contains("is_reply"),
            "false is_reply must be omitted: {json}"
        );
        // ...and a payload with no origin field decodes back to None.
        let back = WakeEnvelope::from_payload(json.as_bytes()).unwrap();
        assert_eq!(back.origin, None);
        assert_eq!(back.trigger, TurnTrigger::Cron);
        assert!(!back.is_reply, "absent is_reply must decode to false");
        // surface_to is likewise absent on the wire when None.
        assert!(
            !json.contains("surface_to"),
            "None surface_to must be omitted: {json}"
        );
        assert_eq!(
            back.surface_to, None,
            "absent surface_to must decode to None"
        );
        // ANAI-199: the default reply-kind is likewise absent on the wire, so a
        // pre-ANAI-199 payload is byte-identical to a post-ANAI-199 one.
        assert!(
            !json.contains("reply_kind"),
            "explicit reply_kind must be omitted: {json}"
        );
        assert_eq!(
            back.reply_kind,
            ReplyKind::Explicit,
            "absent reply_kind must decode to Explicit"
        );
        // ANAI-201: both deadline fields are absent on the wire when unset, so
        // a payload enqueued by a pre-ANAI-201 daemon is byte-identical to this
        // one and decodes without error.
        assert!(
            !json.contains("timeout_secs"),
            "unset timeout fields must be omitted: {json}"
        );
        assert_eq!(back.timeout_secs, None);
        assert_eq!(back.requested_timeout_secs, None);
    }

    #[test]
    fn envelope_reply_flag_round_trips_and_is_present_when_set() {
        // ANAI-122: a terminal reply wake (leg 3) carries is_reply = true and a
        // fresh single-element lineage rooted at the replier, so the consumer
        // grants no further reply-right and origin's leg-4 turn is a leaf.
        let env = WakeEnvelope {
            target: "orchestrator".into(),
            sender: "worker-b".into(),
            message: "here is the result you asked for".into(),
            lineage: WakeLineage::root_at("worker-b"),
            trigger: TurnTrigger::AgentCall,
            origin: None,
            is_reply: true,
            surface_to: Some("discord:1086446153098342510".into()),
            reply_kind: ReplyKind::default(),
            timeout_secs: None,
            requested_timeout_secs: None,
            chain_id: None,
            thread_id: None,
        };
        let json = serde_json::to_string(&env).unwrap();
        assert!(
            json.contains("is_reply"),
            "true is_reply must serialize: {json}"
        );
        let back = WakeEnvelope::from_payload(json.as_bytes()).unwrap();
        assert_eq!(env, back);
        assert!(back.is_reply);
        // ANAI-123: the surfacing route round-trips on the terminal reply leg,
        // so origin's leg-4 turn knows where to post the delegated answer.
        assert_eq!(
            back.surface_to.as_deref(),
            Some("discord:1086446153098342510")
        );
        // The reply roots a fresh chain at the replier: depth 1, so origin's
        // leg-4 turn starts clean and cannot be over-deep.
        assert_eq!(back.lineage.depth(), 1);
        assert_eq!(back.lineage.root(), Some("worker-b"));
    }

    /// ANAI-199: a daemon-synthesized reply must be distinguishable on the wire.
    /// If `reply_kind` did not round-trip, an initiator would read "the target
    /// was never reachable" as the target's considered answer.
    #[test]
    fn synthetic_reply_kind_round_trips_and_is_distinguishable() {
        for kind in [ReplyKind::AutoClose, ReplyKind::Error, ReplyKind::Timeout] {
            let env = WakeEnvelope {
                target: "orchestrator".into(),
                sender: "worker-b".into(),
                message: "the kernel is answering on the callee's behalf".into(),
                lineage: WakeLineage::root_at("worker-b"),
                trigger: TurnTrigger::AgentCall,
                origin: None,
                is_reply: true,
                surface_to: None,
                reply_kind: kind,
                timeout_secs: None,
                requested_timeout_secs: None,
                chain_id: None,
                thread_id: None,
            };
            let json = serde_json::to_string(&env).unwrap();
            assert!(
                json.contains(kind.label()),
                "{kind:?} must serialize as its snake_case label: {json}"
            );
            let back = WakeEnvelope::from_payload(json.as_bytes()).unwrap();
            assert_eq!(env, back);
            assert!(
                back.reply_kind.is_synthetic(),
                "{kind:?} must report as synthetic so an initiator does not \
                 mistake it for the callee's own answer"
            );
        }
        assert!(!ReplyKind::Explicit.is_synthetic());
    }

    /// ANAI-201: a wake enqueued before this leg shipped, and claimed after the
    /// daemon restarts into it, has no `timeout_secs` at all. It must fall back
    /// to the CONFIGURED DEFAULT rather than be treated as unbounded — an
    /// upgrade that left a cohort of in-queue wakes permanently exempt from the
    /// deadline would reintroduce exactly the silent-hang class this closes,
    /// for the wakes most likely to already be stuck.
    #[test]
    fn pre_anai201_payload_decodes_to_the_configured_default_deadline() {
        // Hand-written payload in the pre-ANAI-201 shape: no timeout fields.
        let json = r#"{
            "target": "worker-b",
            "sender": "orchestrator",
            "message": "enqueued by an older daemon",
            "lineage": {"agents": ["orchestrator"]},
            "trigger": "agent_call"
        }"#;
        let back = WakeEnvelope::from_payload(json.as_bytes()).unwrap();
        assert_eq!(back.timeout_secs, None, "the field is genuinely absent");
        assert_eq!(
            back.timeout(),
            std::time::Duration::from_secs(crate::async_reply::DEFAULT_TIMEOUT_SECS),
            "an absent deadline must resolve to the configured default, not to unbounded"
        );
    }

    /// The stamped deadline WINS over the configured default. This is the
    /// clamp-at-send contract: an operator editing `config.toml` mid-flight must
    /// not move the deadline of a correlation already on the queue.
    #[test]
    fn a_stamped_deadline_is_not_overridden_by_configuration() {
        let env = WakeEnvelope {
            target: "worker-b".into(),
            sender: "orchestrator".into(),
            message: "bounded".into(),
            lineage: WakeLineage::root_at("orchestrator"),
            trigger: TurnTrigger::AgentCall,
            origin: None,
            is_reply: false,
            surface_to: None,
            reply_kind: ReplyKind::default(),
            timeout_secs: Some(123),
            requested_timeout_secs: Some(7),
            chain_id: None,
            thread_id: None,
        };
        assert_ne!(123, crate::async_reply::DEFAULT_TIMEOUT_SECS);
        assert_eq!(env.timeout(), std::time::Duration::from_secs(123));
        // The pre-clamp request is preserved so the Timeout body can disclose
        // that the enforced deadline was not the one the sender set.
        assert_eq!(env.requested_timeout_secs, Some(7));
        let back = WakeEnvelope::from_payload(&env.to_payload().unwrap()).unwrap();
        assert_eq!(back, env);
    }

    /// ANAI-209 helper: a plain origination wake, the shape `agent_send_async`
    /// builds.
    fn origination(message: &str) -> WakeEnvelope {
        WakeEnvelope {
            target: "worker-b".into(),
            sender: "orchestrator".into(),
            message: message.into(),
            lineage: WakeLineage::root_at("orchestrator"),
            trigger: TurnTrigger::AgentCall,
            origin: None,
            is_reply: false,
            surface_to: None,
            reply_kind: ReplyKind::default(),
            timeout_secs: Some(90),
            requested_timeout_secs: None,
            chain_id: None,
            thread_id: None,
        }
    }

    #[test]
    fn an_origination_wake_states_the_reply_obligation() {
        let prompt = origination("run the migration").turn_prompt("corr-1");

        // The obligation itself, by name — this is the whole point.
        assert!(
            prompt.contains("agent_reply_async"),
            "the woken turn must be told which tool discharges the debt: {prompt}"
        );
        assert!(
            prompt.contains("MUST"),
            "the obligation must not read as optional"
        );
        // Correlation and counterparty, so the turn can reason about what it owes.
        assert!(prompt.contains("corr-1"));
        assert!(prompt.contains("orchestrator"));
        // The deadline the kernel will actually enforce (ANAI-201), not the default.
        assert!(
            prompt.contains("90s"),
            "the enforced deadline must be disclosed: {prompt}"
        );
        // Refusal is explicitly licensed — the NO SHELL case must not go silent.
        assert!(prompt.contains("refusal is a valid answer"));
        // The sender's actual request survives verbatim.
        assert!(prompt.contains("run the migration"));
    }

    #[test]
    fn a_reply_wake_carries_no_directive() {
        // Leg 4: the initiator's turn is minted NO reply-right, so instructing it
        // to call `agent_reply_async` would order it to fail closed.
        let mut env = origination("here is your answer");
        env.is_reply = true;
        env.reply_kind = ReplyKind::Explicit;

        let prompt = env.turn_prompt("corr-1");
        assert_eq!(
            prompt, "here is your answer",
            "a reply wake must pass through byte-identically"
        );
    }

    #[test]
    fn the_directive_precedes_the_request_body() {
        // Ordering is load-bearing: a directive appended AFTER an arbitrarily long
        // delegated payload is the thing most likely to be skimmed past.
        let prompt = origination("BODY").turn_prompt("corr-1");
        let directive = prompt.find("agent_reply_async").expect("directive present");
        let body = prompt.rfind("BODY").expect("body present");
        assert!(directive < body, "the obligation must lead: {prompt}");
    }

    /// Observed 2026-12-07/08: a callee spent its one-shot reply on "started,
    /// I'll send the sha with the PR", then worked on with no way to report, and
    /// the initiator never heard the result. Requests that said "no reply
    /// needed" pushed callees toward exactly that acknowledgement.
    #[test]
    fn the_directive_rules_out_acknowledgement_replies() {
        let prompt = origination("No reply needed until the PR is up.").turn_prompt("corr-1");
        assert!(
            prompt.contains("the reply is your RESULT and goes last"),
            "the turn must be told the reply comes after the work: {prompt}"
        );
        assert!(
            prompt.contains("no later turn wakes you to finish"),
            "the turn must be told there is no second chance: {prompt}"
        );
        assert!(
            prompt.contains("does not cancel the debt"),
            "a 'no reply needed' request must not read as waiving the reply: {prompt}"
        );
        assert!(
            prompt.contains("If you cannot or should not finish it"),
            "the finish rule must carry its own exit for work that needs a human: {prompt}"
        );
        assert!(
            prompt.contains("a turn cut off at the deadline loses its answer"),
            "the turn must be told to leave time to reply: {prompt}"
        );
        let rule = prompt
            .find("does not cancel the debt")
            .expect("rule present");
        let body = prompt.rfind("No reply needed until").expect("body present");
        assert!(rule < body, "the rule must lead the request body: {prompt}");
    }

    /// ANAI-262: the directive must rule OUT the wrong tool, not merely name the
    /// right one.
    ///
    /// The observed failure is a callee that answers via `channel_send`: the
    /// human sees a reply (ANAI-125 routes the surfacing to the originator's own
    /// channel), the initiating AGENT gets nothing, and the correlation closes
    /// on an ANAI-198 auto-close whose body is "I posted it to Discord" — a
    /// receipt, not an answer. Saying what to call was not enough while the
    /// phantom-action guard was recommending `channel_send` in the same turn.
    #[test]
    fn the_directive_rules_out_channel_send() {
        let prompt = origination("run the migration").turn_prompt("corr-1");
        assert!(
            prompt.contains("channel_send"),
            "the wrong tool must be named to be ruled out: {prompt}"
        );
        assert!(
            prompt.contains("never reaches 'orchestrator'"),
            "the directive must say WHY channel_send fails — that it does not \
             reach the initiator: {prompt}"
        );
        // Still ahead of the payload: the exclusion is part of the directive,
        // not a footnote after an arbitrarily long delegated body.
        let exclusion = prompt.find("channel_send").expect("exclusion present");
        let body = prompt.rfind("run the migration").expect("body present");
        assert!(exclusion < body, "the exclusion must lead: {prompt}");
    }

    /// The exclusion must not leak onto a reply wake either — leg-4 turns get
    /// the body verbatim, and `channel_send` is frequently the CORRECT tool
    /// there (surfacing the answer to a human is exactly leg 4's job).
    #[test]
    fn a_reply_wake_is_not_told_to_avoid_channel_send() {
        let mut env = origination("here is your answer");
        env.is_reply = true;
        let prompt = env.turn_prompt("corr-1");
        assert!(
            !prompt.contains("channel_send"),
            "a reply wake must carry no tool steering at all: {prompt}"
        );
    }

    #[test]
    fn the_disclosed_deadline_tracks_the_fallback_for_a_pre_anai_201_payload() {
        // A wake enqueued before ANAI-201 has no stamped deadline; `timeout()`
        // falls back to config, and the prompt must quote what will be ENFORCED
        // rather than claim the correlation is unbounded.
        let mut env = origination("legacy");
        env.timeout_secs = None;
        let secs = env.timeout().as_secs();
        assert!(env.turn_prompt("corr-1").contains(&format!("{secs}s")));
    }

    /// ANAI-307 P0: a wake already sitting in the queue when the daemon
    /// upgrades has no id fields. It must still decode, with both ids `None`.
    /// The JSON is written out by hand in the exact shape a pre-307 daemon
    /// stored, so this test cannot drift with the struct.
    #[test]
    fn a_pre_anai_307_payload_without_ids_still_decodes() {
        let legacy = br#"{"target":"callee","sender":"caller","message":"hi",
            "lineage":{"agents":["caller","callee"]},"trigger":"agent_call",
            "surface_to":"discord:123","timeout_secs":900}"#;
        let env = WakeEnvelope::from_payload(legacy).expect("legacy payload decodes");
        assert_eq!(env.chain_id, None);
        assert_eq!(env.thread_id, None);
        assert_eq!(env.target, "callee");
        assert_eq!(env.surface_to.as_deref(), Some("discord:123"));
        assert_eq!(env.timeout_secs, Some(900));
        // Re-encoding keeps the ids off the wire.
        let json = String::from_utf8(env.to_payload().unwrap()).unwrap();
        assert!(!json.contains("chain_id"), "{json}");
        assert!(!json.contains("thread_id"), "{json}");
    }

    #[test]
    fn chain_and_thread_ids_round_trip() {
        let mut env = origination("traced");
        env.chain_id = Some("chain-1".into());
        env.thread_id = Some("thread-1".into());
        let back = WakeEnvelope::from_payload(&env.to_payload().unwrap()).unwrap();
        assert_eq!(back.chain_id.as_deref(), Some("chain-1"));
        assert_eq!(back.thread_id.as_deref(), Some("thread-1"));
        assert_eq!(back, env);
    }
}
