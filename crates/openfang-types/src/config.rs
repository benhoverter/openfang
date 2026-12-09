//! Configuration types for the OpenFang kernel.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// Deserialize a `Vec<String>` that tolerates both string and integer elements.
///
/// When channel configs are saved from the web dashboard, numeric IDs (e.g. Discord
/// guild snowflakes, Telegram user IDs) are stored as TOML integers. This helper
/// transparently converts integers back to strings so deserialization never fails.
fn deserialize_string_or_int_vec<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let values: Vec<serde_json::Value> = serde::Deserialize::deserialize(deserializer)?;
    Ok(values
        .into_iter()
        .map(|v| match v {
            serde_json::Value::String(s) => s,
            serde_json::Value::Number(n) => n.to_string(),
            other => other.to_string(),
        })
        .collect())
}

/// Class-to-duration mapping for tier-3 fact staleness (`[fact_staleness]`,
/// ANAI-259).
///
/// Durations live here rather than on the row because "how long is stable"
/// is an operator's judgment and "is this claim stable" is the writer's. Held
/// symbolically on the row, retuned in one place — the same split as
/// [`ContextConfig::working_set_ratio`].
///
/// There is deliberately no `permanent_days`: `permanent` means *never
/// doubted*, and a duration for it would be a contradiction with a number
/// attached.
///
/// Must be a ladder — `volatile_days <= active_days <= stable_days`. An
/// inverted config is refused at install time (the compiled defaults stay
/// live and an error is logged) rather than quietly making `stable` the
/// twitchiest class in the system.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FactStalenessConfig {
    /// Days before a `stable` claim is marked for re-verification.
    /// Architecture, process, team ownership.
    pub stable_days: f64,
    /// Days before an `active` claim is marked. Also the class every
    /// unclassified claim is read as, so this is the fleet's default clock.
    pub active_days: f64,
    /// Days before a `volatile` claim is marked. Deploy state, `HEAD`.
    pub volatile_days: f64,
}

impl Default for FactStalenessConfig {
    fn default() -> Self {
        Self {
            stable_days: 90.0,
            active_days: 7.0,
            volatile_days: 1.0,
        }
    }
}

/// Context-window policy exposed in the `[context]` config section (ANAI-260).
///
/// Fleet-wide, deliberately not per-agent. A per-agent working-set target
/// would need someone to know that agent's steady-state token curve, which
/// nobody does; the realistic outcome is dozens of manifests carrying the
/// default and two hand-fiddled ones drifting out of sync with the code. The
/// per-agent escape hatch already exists and is coarser on purpose:
/// `max_history_messages` in a manifest is honoured verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ContextConfig {
    /// Fraction of the model's real context window we *want* to sit at.
    ///
    /// Sets the compactor's proactive trigger — the lowest rung of the
    /// ladder — and nothing else. The 0.85 safety valve and 0.92 emergency
    /// path are pressure ratios and stay pinned.
    ///
    /// Ships at `0.70`, identical to the compiled default, so landing this
    /// changes no behaviour. Lower it on a second bounce (0.40 is the
    /// interesting sweep point) and watch the `context_pressure` log target
    /// for compaction frequency and cost.
    ///
    /// Must satisfy `0.10 <= working_set_ratio < 0.85`. A value outside that
    /// range is refused at install time — the compiled default stays live and
    /// an error is logged — rather than clamped into something the operator
    /// did not ask for.
    pub working_set_ratio: f64,

    /// Fraction of the window below which the compactor's *message-count*
    /// trigger is ignored (ANAI-278).
    ///
    /// The compactor has two triggers and only one of them has ever fired.
    /// `working_set_ratio` (tokens) has never triggered a compaction in the
    /// system's history; the count trigger fires whenever a session passes 30
    /// messages *and* clears this floor, which for a working agent is roughly
    /// every ninety minutes. On 2026-09-15 it spent 88 verbatim messages of
    /// `kimiya-alpha`'s session at 50,050 tokens — exactly this floor — with
    /// ~150,000 tokens of window unused.
    ///
    /// Ships at `0.25`, identical to the compiled default, so landing the
    /// knob changes no behaviour. Raise it on a second bounce (`0.35` keeps
    /// the count path as a real backstop slightly ahead of the token path;
    /// setting it at or above `working_set_ratio` retires the count path
    /// entirely) and watch `context_pressure` for a `reason=Tokens` line —
    /// which the fleet has never yet logged.
    ///
    /// Must satisfy `0.10 <= count_trigger_min_token_ratio < 0.85`, refused
    /// rather than clamped at install time. Below the floor is the
    /// pre-ANAI-243 defect where near-empty sessions were compacted; at or
    /// above the safety valve the dumb drain has already run.
    pub count_trigger_min_token_ratio: f64,

    /// `[context.turn_context]` — the canonical home of the per-turn context
    /// envelope (ANAI-280). `None` means the section was not written here;
    /// the deprecated root `[turn_context]` is then used. See
    /// [`KernelConfig::turn_context_config`].
    ///
    /// Optional rather than defaulted on purpose: "absent" and "written with
    /// the default values" have to be distinguishable, or the nested spelling
    /// would silently outrank a deliberately-set root one.
    #[serde(default)]
    pub turn_context: Option<TurnContextConfig>,

    /// `[context.prompt_budgets]` — character caps for the prompt files and
    /// sections the prompt builder truncates. See [`PromptBudgetsConfig`].
    #[serde(default)]
    pub prompt_budgets: PromptBudgetsConfig,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            working_set_ratio: 0.70,
            count_trigger_min_token_ratio: 0.25,
            turn_context: None,
            prompt_budgets: PromptBudgetsConfig::DEFAULT,
        }
    }
}

/// Character caps for the prompt files and sections, exposed as
/// `[context.prompt_budgets]`.
///
/// Units are characters, not bytes or tokens. A section over its cap keeps its
/// head, gets a marker that says where the rest is, and logs a warning (see
/// `prompt_builder::cap_section`). Every field is optional: an empty or absent
/// section is exactly the compiled defaults below.
///
/// Fleet-wide, not per-agent, and applied on every turn of every agent: a
/// raised cap costs prompt tokens only for agents whose file is actually that
/// long, but it costs them on every turn.
///
/// Per-row recall budgets are deliberately not here; they belong to the
/// memory subsystem's ranking policy.
///
/// A value below that field's [`Self::MINIMUM`] or above [`Self::MAX`] is
/// refused for that field only: the compiled default stays live and boot logs
/// an error. Refused rather than clamped, on the same terms as
/// `working_set_ratio`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PromptBudgetsConfig {
    /// AGENTS.md. Sized 2026-10-18 from 86 workspaces; largest was 14.2 K.
    pub agents_md: usize,
    /// `~/.openfang/RULES.md`, shared by every agent. A cut here drops a rule
    /// from the whole fleet at once, so treat this as a guard, not a target.
    pub rules_md: usize,
    /// SOUL.md. Largest was 14.3 K on 2026-10-18.
    pub soul_md: usize,
    /// IDENTITY.md. Largest was 1.9 K on 2026-10-18.
    pub identity_md: usize,
    /// USER.md. Largest was 2.9 K on 2026-11-20.
    pub user_md: usize,
    /// MEMORY.md. The managed block is kept whole and the prose absorbs the
    /// cut (ANAI-303). Largest was 29.7 K on 2026-10-18.
    pub memory_md: usize,
    /// BOOTSTRAP.md. Largest was 2.5 K on 2026-10-18.
    pub bootstrap_md: usize,
    /// HEARTBEAT.md, the autonomous checklist.
    pub heartbeat_md: usize,
    /// `context.md`, re-read every turn.
    pub context_md: usize,
    /// The workspace context section (project type, context files).
    pub workspace_context: usize,
    /// Prompt context contributed by prompt-only skills, all skills together.
    pub skill_prompt_context: usize,
    /// Cross-channel canonical summary. Changes every turn and caches poorly,
    /// so keep headroom modest. Max stored was 8,869 on 2026-10-19.
    pub canonical_context: usize,
}

impl PromptBudgetsConfig {
    /// The compiled defaults. `const` so tests and callers can read a single
    /// default without building the whole struct.
    pub const DEFAULT: Self = Self {
        agents_md: 16_000,
        rules_md: 20_000,
        soul_md: 16_000,
        identity_md: 2_500,
        user_md: 3_000,
        memory_md: 32_000,
        bootstrap_md: 3_000,
        heartbeat_md: 1_000,
        context_md: 8_000,
        workspace_context: 1_000,
        skill_prompt_context: 2_000,
        canonical_context: 12_000,
    };

    /// Smallest accepted cap per field: half the compiled default, so a cap
    /// can be tightened but not set low enough to gut a section. `rules_md`
    /// cannot go below its default at all: a cut there drops operating rules
    /// from every agent at once.
    pub const MINIMUM: Self = Self {
        agents_md: Self::DEFAULT.agents_md / 2,
        rules_md: Self::DEFAULT.rules_md,
        soul_md: Self::DEFAULT.soul_md / 2,
        identity_md: Self::DEFAULT.identity_md / 2,
        user_md: Self::DEFAULT.user_md / 2,
        memory_md: Self::DEFAULT.memory_md / 2,
        bootstrap_md: Self::DEFAULT.bootstrap_md / 2,
        heartbeat_md: Self::DEFAULT.heartbeat_md / 2,
        context_md: Self::DEFAULT.context_md / 2,
        workspace_context: Self::DEFAULT.workspace_context / 2,
        skill_prompt_context: Self::DEFAULT.skill_prompt_context / 2,
        canonical_context: Self::DEFAULT.canonical_context / 2,
    };

    /// Largest accepted cap: the kernel's 1 MiB read ceiling for these files.
    /// A character cap above it can never bite, so it is a typo, not a policy.
    pub const MAX: usize = 1024 * 1024;

    /// The field values in declaration order, paired with their names.
    fn values(&self) -> [(&'static str, usize); 12] {
        [
            ("agents_md", self.agents_md),
            ("rules_md", self.rules_md),
            ("soul_md", self.soul_md),
            ("identity_md", self.identity_md),
            ("user_md", self.user_md),
            ("memory_md", self.memory_md),
            ("bootstrap_md", self.bootstrap_md),
            ("heartbeat_md", self.heartbeat_md),
            ("context_md", self.context_md),
            ("workspace_context", self.workspace_context),
            ("skill_prompt_context", self.skill_prompt_context),
            ("canonical_context", self.canonical_context),
        ]
    }

    /// `(name, configured, default, minimum)` for every field, in
    /// declaration order.
    fn fields(&self) -> [(&'static str, usize, usize, usize); 12] {
        let (d, m) = (Self::DEFAULT.values(), Self::MINIMUM.values());
        let v = self.values();
        std::array::from_fn(|i| (v[i].0, v[i].1, d[i].1, m[i].1))
    }

    fn in_range(v: usize, min: usize) -> bool {
        (min..=Self::MAX).contains(&v)
    }

    /// One message per refused field, for the boot log. Empty when every
    /// field is usable.
    pub fn errors(&self) -> Vec<String> {
        self.fields()
            .into_iter()
            .filter(|(_, v, _, m)| !Self::in_range(*v, *m))
            .map(|(name, v, d, m)| {
                if v < m && m == d {
                    format!(
                        "[context.prompt_budgets] {name} = {v} cannot be lowered below \
                         its default {d}; keeping the default {d}"
                    )
                } else {
                    format!(
                        "[context.prompt_budgets] {name} = {v} is outside {}..={}; \
                         keeping the default {d}",
                        m,
                        Self::MAX
                    )
                }
            })
            .collect()
    }

    /// Fields that differ from the compiled default, for the boot log.
    pub fn overrides(&self) -> Vec<(&'static str, usize)> {
        self.effective()
            .fields()
            .into_iter()
            .filter(|(_, v, d, _)| v != d)
            .map(|(name, v, _, _)| (name, v))
            .collect()
    }

    /// Effective fields set below their compiled default, as
    /// `(name, value, default)`, so boot can log a cut louder than a raise.
    pub fn lowered(&self) -> Vec<(&'static str, usize, usize)> {
        self.effective()
            .fields()
            .into_iter()
            .filter(|(_, v, d, _)| v < d)
            .map(|(name, v, d, _)| (name, v, d))
            .collect()
    }

    /// The budgets the prompt builder should use: each refused field replaced
    /// by its compiled default, every other field as configured.
    pub fn effective(&self) -> Self {
        let (d, m) = (Self::DEFAULT, Self::MINIMUM);
        let pick = |v: usize, d: usize, m: usize| if Self::in_range(v, m) { v } else { d };
        Self {
            agents_md: pick(self.agents_md, d.agents_md, m.agents_md),
            rules_md: pick(self.rules_md, d.rules_md, m.rules_md),
            soul_md: pick(self.soul_md, d.soul_md, m.soul_md),
            identity_md: pick(self.identity_md, d.identity_md, m.identity_md),
            user_md: pick(self.user_md, d.user_md, m.user_md),
            memory_md: pick(self.memory_md, d.memory_md, m.memory_md),
            bootstrap_md: pick(self.bootstrap_md, d.bootstrap_md, m.bootstrap_md),
            heartbeat_md: pick(self.heartbeat_md, d.heartbeat_md, m.heartbeat_md),
            context_md: pick(self.context_md, d.context_md, m.context_md),
            workspace_context: pick(
                self.workspace_context,
                d.workspace_context,
                m.workspace_context,
            ),
            skill_prompt_context: pick(
                self.skill_prompt_context,
                d.skill_prompt_context,
                m.skill_prompt_context,
            ),
            canonical_context: pick(
                self.canonical_context,
                d.canonical_context,
                m.canonical_context,
            ),
        }
    }
}

impl Default for PromptBudgetsConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Kind-aware recall ranking, exposed in the `[recall]` config section
/// (ANAI-233).
///
/// Vector recall ranks its candidate window on raw cosine similarity, where a
/// distilled episode summary competes against transcript sediment that
/// outnumbers it by three orders of magnitude and loses. ANAI-232's shadow
/// mode measured the fix before shipping it: in one log window every logged
/// recall differed under the weights, the direction never reversed (summaries
/// and facts in, turns out), and the deepest corpus in the fleet surfaced
/// **zero** summaries in its top-5 under pure cosine.
///
/// The values live here rather than as constants because the final test of
/// this work is qualitative — the log can prove the composition changed, not
/// that the answers got better — so the operator needs to sweep them without
/// a rebuild. Same reasoning as [`ContextConfig::working_set_ratio`] and
/// [`FactStalenessConfig`].
///
/// Fleet-wide, deliberately not per-agent: a per-agent ranking policy would
/// need someone to know that agent's corpus mix, and the realistic outcome is
/// a hundred manifests carrying the default.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RecallConfig {
    /// Apply the per-kind weights to what recall actually returns.
    ///
    /// Ships `false`, so landing ANAI-233 changes no behaviour: recall stays
    /// on pure cosine and the shadow log keeps reporting what the weights
    /// would have done. Flip it on a second bounce — the two-bounce rule, so
    /// a regression has one candidate cause instead of two.
    ///
    /// Shadow logging is unaffected by this switch. Turning the weights off
    /// does not blind the instrument.
    pub kind_weights_enabled: bool,
    /// Multiplier for `summary` rows. Defaults to `1.25`.
    ///
    /// Raised from shadow mode's timid 1.15: `baseline_summaries=0` on a
    /// 130-candidate window is a summary corpus that never reaches the cut
    /// line, not one arriving just under it.
    pub summary_weight: f64,
    /// Multiplier for `fact` rows. Defaults to `1.0` — neutral.
    ///
    /// Lowered from shadow mode's 1.25, and the inversion is deliberate:
    /// facts now reach the prompt through the rehydration pack (ANAI-247),
    /// through `memory_fact` reads (ANAI-259) and through the managed
    /// `MEMORY.md` block (ANAI-212). Boosting them in recall as well spends
    /// the window twice on the same handful of claims, displacing the one
    /// kind that has no other door.
    ///
    /// Must be `>= 1.0`: weighting promotes a kind, it never demotes one. A
    /// value outside `1.0 ..= 3.0` is refused at install time — the compiled
    /// defaults stay live and an error is logged — rather than clamped into
    /// something the operator did not ask for.
    pub fact_weight: f64,
    /// Largest share of a recall's returned rows that `summary` may hold.
    /// Defaults to `0.6` — three slots of five.
    ///
    /// A weight cannot express mix. `summary_weight` multiplies every summary
    /// by the same factor, so on a corpus whose summaries score in one band it
    /// does not move the cut line, it replaces the returned set: the fleet log
    /// showed 25 of 43 live recalls returning five summaries and zero verbatim
    /// rows. An agent in that state has nothing exact left to quote — ids,
    /// names and precise wording survive only in the verbatim rows — which is
    /// ANAI-230's failure inverted rather than fixed.
    ///
    /// So the cap is structural: the weights still decide which summaries and
    /// in what order, the cap decides only how many slots they may hold.
    /// Deferred summaries are re-ordered, never dropped — if there are too few
    /// non-summary candidates to fill the set they come back at the tail, so
    /// the cap can never shrink a result.
    ///
    /// Unlike the weights this ships **live**, because it is a bound on a
    /// change that is already live and observed misbehaving. `1.0` is the
    /// off-switch and restores the pre-cap behaviour without a rebuild; a
    /// value outside `0.2 ..= 1.0` is refused at install time and the compiled
    /// default stays in force.
    pub summary_slot_ratio: f64,
}

impl Default for RecallConfig {
    fn default() -> Self {
        Self {
            kind_weights_enabled: false,
            summary_weight: 1.25,
            fact_weight: 1.0,
            summary_slot_ratio: 0.6,
        }
    }
}

/// DM (direct message) policy for a channel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DmPolicy {
    /// Respond to all DMs.
    #[default]
    Respond,
    /// Only respond to DMs from allowed users.
    AllowedOnly,
    /// Ignore all DMs.
    Ignore,
}

/// Group message policy for a channel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroupPolicy {
    /// Respond to all group messages.
    All,
    /// Only respond when mentioned (@bot).
    #[default]
    MentionOnly,
    /// Only respond to slash commands.
    CommandsOnly,
    /// Ignore all group messages.
    Ignore,
}

/// Prefix style applied to outbound agent messages on a channel.
///
/// When enabled, the channel bridge wraps the responding agent's reply with its
/// name so end-users can tell which agent authored the message when multiple
/// agents share the same channel. Default is `Off` to preserve existing
/// behavior.
///
/// Platform-native identity (e.g. Slack per-message bot username override,
/// Discord embed author field) is intentionally out of scope here and will be
/// addressed in a follow-up.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixStyle {
    /// No prefix — byte-identical to pre-feature behavior.
    #[default]
    Off,
    /// Plain bracketed name: `[agent-name] text`.
    Bracket,
    /// Bold bracketed name via markdown: `**[agent-name]** text`.
    /// Renders bold on platforms that support markdown (Discord, Telegram
    /// markdown mode, Slack mrkdwn treats it as bold too).
    BoldBracket,
}

/// Output format hint for channel-specific message formatting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    /// Standard Markdown (default).
    #[default]
    Markdown,
    /// Telegram HTML subset.
    TelegramHtml,
    /// Slack mrkdwn format.
    SlackMrkdwn,
    /// Plain text (no formatting).
    PlainText,
}

/// Per-channel behavior overrides.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ChannelOverrides {
    /// Model override (uses agent's default if None).
    pub model: Option<String>,
    /// System prompt override.
    pub system_prompt: Option<String>,
    /// DM policy.
    pub dm_policy: DmPolicy,
    /// Group message policy.
    pub group_policy: GroupPolicy,
    /// Per-user rate limit (messages per minute, 0 = unlimited).
    pub rate_limit_per_user: u32,
    /// Enable thread replies.
    pub threading: bool,
    /// Output format override.
    pub output_format: Option<OutputFormat>,
    /// Usage footer mode override.
    pub usage_footer: Option<UsageFooterMode>,
    /// Typing indicator mode override.
    pub typing_mode: Option<TypingMode>,
    /// Whether to send lifecycle emoji reactions (⏳🤔✅❌) on messages.
    /// Defaults to true. Set to false to suppress automatic reactions (e.g. on Telegram).
    #[serde(default = "default_true")]
    pub lifecycle_reactions: bool,
    /// Prefix outbound messages with the responding agent's name.
    ///
    /// Defaults to `PrefixStyle::Off` so enabling this feature is opt-in per
    /// channel and existing configs keep their current output byte-for-byte.
    #[serde(default)]
    pub prefix_agent_name: PrefixStyle,
}

impl Default for ChannelOverrides {
    fn default() -> Self {
        Self {
            model: None,
            system_prompt: None,
            dm_policy: DmPolicy::default(),
            group_policy: GroupPolicy::default(),
            rate_limit_per_user: 0,
            threading: false,
            output_format: None,
            usage_footer: None,
            typing_mode: None,
            lifecycle_reactions: true,
            prefix_agent_name: PrefixStyle::Off,
        }
    }
}

/// Controls what usage info appears in response footers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageFooterMode {
    /// Don't show usage info.
    Off,
    /// Show token counts only.
    Tokens,
    /// Show estimated cost only.
    Cost,
    /// Show tokens + cost (default).
    #[default]
    Full,
}

/// Kernel operating mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelMode {
    /// Conservative mode — no auto-updates, pinned models, stability-first.
    Stable,
    /// Default balanced mode.
    #[default]
    Default,
    /// Developer mode — experimental features enabled.
    Dev,
}

/// User configuration for RBAC multi-user support.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserConfig {
    /// User display name.
    pub name: String,
    /// User role (owner, admin, user, viewer).
    #[serde(default = "default_role")]
    pub role: String,
    /// Channel bindings: maps channel platform IDs to this user.
    /// e.g., {"telegram": "123456", "discord": "987654"}
    #[serde(default)]
    pub channel_bindings: HashMap<String, String>,
    /// Optional API key hash for API authentication.
    #[serde(default)]
    pub api_key_hash: Option<String>,
}

fn default_role() -> String {
    "user".to_string()
}

/// Web search provider selection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchProvider {
    /// Brave Search API.
    Brave,
    /// Tavily AI-agent-native search.
    Tavily,
    /// Perplexity AI search.
    Perplexity,
    /// DuckDuckGo HTML (no API key needed).
    DuckDuckGo,
    /// SearXNG self-hosted search (no API key needed).
    Searxng,
    /// Auto-select based on available API keys (Tavily → Brave → Perplexity → Searxng → DuckDuckGo).
    #[default]
    Auto,
}

/// Web tools configuration (search + fetch).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WebConfig {
    /// Which search provider to use.
    pub search_provider: SearchProvider,
    /// Cache TTL in minutes (0 = disabled).
    pub cache_ttl_minutes: u64,
    /// Brave Search configuration.
    pub brave: BraveSearchConfig,
    /// Tavily Search configuration.
    pub tavily: TavilySearchConfig,
    /// Perplexity Search configuration.
    pub perplexity: PerplexitySearchConfig,
    /// SearXNG Search configuration.
    pub searxng: SearxngSearchConfig,
    /// Web fetch configuration.
    pub fetch: WebFetchConfig,
}

impl Default for WebConfig {
    fn default() -> Self {
        Self {
            search_provider: SearchProvider::default(),
            cache_ttl_minutes: 15,
            brave: BraveSearchConfig::default(),
            tavily: TavilySearchConfig::default(),
            perplexity: PerplexitySearchConfig::default(),
            searxng: SearxngSearchConfig::default(),
            fetch: WebFetchConfig::default(),
        }
    }
}

/// Brave Search API configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BraveSearchConfig {
    /// Env var name holding the API key.
    pub api_key_env: String,
    /// Maximum results to return.
    pub max_results: usize,
    /// Country code for search localization (e.g., "US").
    pub country: String,
    /// Search language (e.g., "en").
    pub search_lang: String,
    /// Freshness filter (e.g., "pd" = past day, "pw" = past week).
    pub freshness: String,
}

impl Default for BraveSearchConfig {
    fn default() -> Self {
        Self {
            api_key_env: "BRAVE_API_KEY".to_string(),
            max_results: 5,
            country: String::new(),
            search_lang: String::new(),
            freshness: String::new(),
        }
    }
}

/// Tavily Search API configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TavilySearchConfig {
    /// Env var name holding the API key.
    pub api_key_env: String,
    /// Search depth: "basic" or "advanced".
    pub search_depth: String,
    /// Maximum results to return.
    pub max_results: usize,
    /// Include AI-generated answer summary.
    pub include_answer: bool,
}

impl Default for TavilySearchConfig {
    fn default() -> Self {
        Self {
            api_key_env: "TAVILY_API_KEY".to_string(),
            search_depth: "basic".to_string(),
            max_results: 5,
            include_answer: true,
        }
    }
}

/// Perplexity Search API configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PerplexitySearchConfig {
    /// Env var name holding the API key.
    pub api_key_env: String,
    /// Model to use for search (e.g., "sonar").
    pub model: String,
}

impl Default for PerplexitySearchConfig {
    fn default() -> Self {
        Self {
            api_key_env: "PERPLEXITY_API_KEY".to_string(),
            model: "sonar".to_string(),
        }
    }
}

/// SearXNG self-hosted search configuration.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SearxngSearchConfig {
    /// Base URL of the SearXNG instance (e.g., "https://search.example.com").
    pub url: String,
}

/// Web fetch configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WebFetchConfig {
    /// Maximum bytes to return in content. Content exceeding this is
    /// truncated (byte-boundary-safe). Accepts the legacy `max_chars`
    /// key for backward compatibility.
    #[serde(alias = "max_chars")]
    pub max_bytes: usize,
    /// Maximum response body size in bytes.
    pub max_response_bytes: usize,
    /// HTTP request timeout in seconds.
    pub timeout_secs: u64,
    /// Enable HTML→Markdown readability extraction.
    pub readability: bool,
    /// SSRF allowlist for self-hosted environments.
    ///
    /// Entries can be exact hostnames (`"n8n.local"`), wildcard domains
    /// (`"*.olares.com"`), or CIDR ranges (`"10.0.0.0/8"`).
    ///
    /// Allowlisted hosts bypass the private-IP check but **never** bypass
    /// cloud metadata endpoint blocking (169.254.169.254, metadata.google.internal, etc.).
    #[serde(default)]
    pub ssrf_allowed_hosts: Vec<String>,
}

impl Default for WebFetchConfig {
    fn default() -> Self {
        Self {
            max_bytes: 250_000,
            max_response_bytes: 10 * 1024 * 1024, // 10 MB
            timeout_secs: 30,
            readability: true,
            ssrf_allowed_hosts: Vec::new(),
        }
    }
}

/// Browser automation configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BrowserConfig {
    /// Enable the built-in CDP browser tools (browser_navigate, browser_click,
    /// etc.).  Set to `false` when using an external browser MCP server such as
    /// CamoFox, which replaces these tools with its own set.
    pub enabled: bool,
    /// Run browser in headless mode (no visible window).
    pub headless: bool,
    /// Viewport width in pixels.
    pub viewport_width: u32,
    /// Viewport height in pixels.
    pub viewport_height: u32,
    /// Per-action timeout in seconds.
    pub timeout_secs: u64,
    /// Idle timeout — auto-close session after this many seconds of inactivity.
    pub idle_timeout_secs: u64,
    /// Maximum concurrent browser sessions.
    pub max_sessions: usize,
    /// Maximum characters of extracted page content returned by
    /// `browser_read_page`. Content longer than this is truncated with a
    /// `... (truncated)` marker; the pre-truncation length is logged.
    ///
    /// A rendered page is denser than raw HTML and lands directly in the
    /// agent's context window, so this is deliberately lower than
    /// `[web.fetch] max_bytes`.
    pub max_content_chars: usize,
    /// Path to Chromium/Chrome binary. Auto-detected if None.
    pub chromium_path: Option<String>,
}

impl Default for BrowserConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            headless: true,
            viewport_width: 1280,
            viewport_height: 720,
            timeout_secs: 30,
            idle_timeout_secs: 300,
            max_sessions: 5,
            max_content_chars: 150_000,
            chromium_path: None,
        }
    }
}

/// Config hot-reload mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReloadMode {
    /// No automatic reloading.
    Off,
    /// Full restart on config change.
    Restart,
    /// Hot-reload safe sections only (channels, skills, heartbeat).
    Hot,
    /// Hot-reload where possible, flag restart-required otherwise.
    #[default]
    Hybrid,
}

/// Configuration for config file watching and hot-reload.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ReloadConfig {
    /// Reload mode. Default: hybrid.
    pub mode: ReloadMode,
    /// Debounce window in milliseconds. Default: 500.
    pub debounce_ms: u64,
}

impl Default for ReloadConfig {
    fn default() -> Self {
        Self {
            mode: ReloadMode::default(),
            debounce_ms: 500,
        }
    }
}

/// Webhook trigger authentication configuration.
///
/// Controls the `/hooks/wake` and `/hooks/agent` endpoints for external
/// systems to trigger agent actions.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WebhookTriggerConfig {
    /// Enable webhook trigger endpoints. Default: false.
    pub enabled: bool,
    /// Env var name holding the bearer token (NOT the token itself).
    /// MUST be set if enabled=true. Token must be >= 32 chars.
    pub token_env: String,
    /// Max payload size in bytes. Default: 65536.
    pub max_payload_bytes: usize,
    /// Rate limit: max requests per minute per IP. Default: 30.
    pub rate_limit_per_minute: u32,
}

impl Default for WebhookTriggerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            token_env: "OPENFANG_WEBHOOK_TOKEN".to_string(),
            max_payload_bytes: 65536,
            rate_limit_per_minute: 30,
        }
    }
}

/// Fallback provider chain — tried in order if the primary provider fails.
///
/// Configurable in `config.toml` under `[[fallback_providers]]`:
/// ```toml
/// [[fallback_providers]]
/// provider = "ollama"
/// model = "llama3.2:latest"
/// ```
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FallbackProviderConfig {
    /// Provider name (e.g., "ollama", "groq").
    pub provider: String,
    /// Model to use from this provider.
    pub model: String,
    /// Environment variable for API key (empty for local providers).
    #[serde(default)]
    pub api_key_env: String,
    /// Base URL override (uses catalog default if None).
    #[serde(default)]
    pub base_url: Option<String>,
    /// Per-message subprocess turn timeout in seconds for this fallback.
    ///
    /// Forwarded to `DriverConfig.subprocess_timeout_secs` when this fallback
    /// is constructed. Currently honored only by `provider = "claude-code"`;
    /// other providers accept the field for forward-compatibility but ignore
    /// it today. The `OPENFANG_SUBPROCESS_TIMEOUT_SECS` env var, if set, wins
    /// over this field at driver-construction time.
    #[serde(default)]
    pub subprocess_timeout_secs: Option<u64>,
}

/// Text-to-speech configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TtsConfig {
    /// Enable TTS. Default: false.
    pub enabled: bool,
    /// Default provider: "openai" or "elevenlabs".
    pub provider: Option<String>,
    /// OpenAI TTS settings.
    pub openai: TtsOpenAiConfig,
    /// ElevenLabs TTS settings.
    pub elevenlabs: TtsElevenLabsConfig,
    /// Max text length for TTS (chars). Default: 4096.
    pub max_text_length: usize,
    /// Timeout per TTS request in seconds. Default: 30.
    pub timeout_secs: u64,
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: None,
            openai: TtsOpenAiConfig::default(),
            elevenlabs: TtsElevenLabsConfig::default(),
            max_text_length: 4096,
            timeout_secs: 30,
        }
    }
}

/// OpenAI TTS settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TtsOpenAiConfig {
    /// Voice: alloy, echo, fable, onyx, nova, shimmer. Default: "alloy".
    pub voice: String,
    /// Model: "tts-1" or "tts-1-hd". Default: "tts-1".
    pub model: String,
    /// Output format: "mp3", "opus", "aac", "flac". Default: "mp3".
    pub format: String,
    /// Speed: 0.25 to 4.0. Default: 1.0.
    pub speed: f32,
}

impl Default for TtsOpenAiConfig {
    fn default() -> Self {
        Self {
            voice: "alloy".to_string(),
            model: "tts-1".to_string(),
            format: "mp3".to_string(),
            speed: 1.0,
        }
    }
}

/// ElevenLabs TTS settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TtsElevenLabsConfig {
    /// Voice ID. Default: "21m00Tcm4TlvDq8ikWAM" (Rachel).
    pub voice_id: String,
    /// Model ID. Default: "eleven_monolingual_v1".
    pub model_id: String,
    /// Stability (0.0-1.0). Default: 0.5.
    pub stability: f32,
    /// Similarity boost (0.0-1.0). Default: 0.75.
    pub similarity_boost: f32,
}

impl Default for TtsElevenLabsConfig {
    fn default() -> Self {
        Self {
            voice_id: "21m00Tcm4TlvDq8ikWAM".to_string(),
            model_id: "eleven_monolingual_v1".to_string(),
            stability: 0.5,
            similarity_boost: 0.75,
        }
    }
}

/// Docker container sandbox configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DockerSandboxConfig {
    /// Enable Docker sandbox. Default: false.
    pub enabled: bool,
    /// Docker image for exec sandbox. Default: "python:3.12-slim".
    pub image: String,
    /// Container name prefix. Default: "openfang-sandbox".
    pub container_prefix: String,
    /// Working directory inside container. Default: "/workspace".
    pub workdir: String,
    /// Network mode: "none", "bridge", or custom. Default: "none".
    pub network: String,
    /// Memory limit (e.g., "256m", "1g"). Default: "512m".
    pub memory_limit: String,
    /// CPU limit (e.g., 0.5, 1.0, 2.0). Default: 1.0.
    pub cpu_limit: f64,
    /// Max execution time in seconds. Default: 60.
    pub timeout_secs: u64,
    /// Read-only root filesystem. Default: true.
    pub read_only_root: bool,
    /// Additional capabilities to add. Default: empty (drop all).
    pub cap_add: Vec<String>,
    /// tmpfs mounts. Default: ["/tmp:size=64m"].
    pub tmpfs: Vec<String>,
    /// PID limit. Default: 100.
    pub pids_limit: u32,
    /// Docker sandbox mode: off, non_main, all. Default: off.
    #[serde(default)]
    pub mode: DockerSandboxMode,
    /// Container lifecycle scope. Default: session.
    #[serde(default)]
    pub scope: DockerScope,
    /// Cooldown before reusing a released container (seconds). Default: 300.
    #[serde(default = "default_reuse_cool_secs")]
    pub reuse_cool_secs: u64,
    /// Idle timeout — destroy containers after N seconds of inactivity. Default: 86400 (24h).
    #[serde(default = "default_docker_idle_timeout")]
    pub idle_timeout_secs: u64,
    /// Maximum age before forced destruction (seconds). Default: 604800 (7 days).
    #[serde(default = "default_docker_max_age")]
    pub max_age_secs: u64,
    /// Paths blocked from bind mounting.
    #[serde(default)]
    pub blocked_mounts: Vec<String>,
}

fn default_reuse_cool_secs() -> u64 {
    300
}
fn default_docker_idle_timeout() -> u64 {
    86400
}
fn default_docker_max_age() -> u64 {
    604800
}

impl Default for DockerSandboxConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            image: "python:3.12-slim".to_string(),
            container_prefix: "openfang-sandbox".to_string(),
            workdir: "/workspace".to_string(),
            network: "none".to_string(),
            memory_limit: "512m".to_string(),
            cpu_limit: 1.0,
            timeout_secs: 60,
            read_only_root: true,
            cap_add: Vec::new(),
            tmpfs: vec!["/tmp:size=64m".to_string()],
            pids_limit: 100,
            mode: DockerSandboxMode::Off,
            scope: DockerScope::Session,
            reuse_cool_secs: default_reuse_cool_secs(),
            idle_timeout_secs: default_docker_idle_timeout(),
            max_age_secs: default_docker_max_age(),
            blocked_mounts: Vec::new(),
        }
    }
}

/// Device pairing configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PairingConfig {
    /// Enable device pairing. Default: false.
    pub enabled: bool,
    /// Max paired devices. Default: 10.
    pub max_devices: usize,
    /// Pairing token expiry in seconds. Default: 300 (5 min).
    pub token_expiry_secs: u64,
    /// Push notification provider: "none", "ntfy", "gotify".
    pub push_provider: String,
    /// Ntfy server URL (if push_provider = "ntfy").
    pub ntfy_url: Option<String>,
    /// Ntfy topic (if push_provider = "ntfy").
    pub ntfy_topic: Option<String>,
}

impl Default for PairingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_devices: 10,
            token_expiry_secs: 300,
            push_provider: "none".to_string(),
            ntfy_url: None,
            ntfy_topic: None,
        }
    }
}

/// Extensions & integrations configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ExtensionsConfig {
    /// Enable auto-reconnect for MCP integrations.
    pub auto_reconnect: bool,
    /// Maximum reconnect attempts before giving up.
    pub reconnect_max_attempts: u32,
    /// Maximum backoff duration in seconds.
    pub reconnect_max_backoff_secs: u64,
    /// Health check interval in seconds.
    pub health_check_interval_secs: u64,
}

impl Default for ExtensionsConfig {
    fn default() -> Self {
        Self {
            auto_reconnect: true,
            reconnect_max_attempts: 10,
            reconnect_max_backoff_secs: 300,
            health_check_interval_secs: 60,
        }
    }
}

/// Credential vault configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VaultConfig {
    /// Whether the vault is enabled (auto-detected if vault.enc exists).
    pub enabled: bool,
    /// Custom vault file path (default: ~/.openfang/vault.enc).
    pub path: Option<PathBuf>,
}

impl Default for VaultConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            path: None,
        }
    }
}

/// Agent binding — routes specific channel/account/peer patterns to agents.
///
/// `deny_unknown_fields` so typos at the binding level (e.g. `match_rule` →
/// `match_rules`) fail loudly at config-load instead of silently leaving the
/// rule defaulted to "match everything".
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentBinding {
    /// Target agent name or ID.
    pub agent: String,
    /// Match criteria (all specified fields must match).
    pub match_rule: BindingMatchRule,
}

/// Lowercased channel-name strings whose adapters place a channel/conversation/
/// room/space/chat ID directly in `ChannelMessage::sender.platform_id` (these
/// adapters overload that field because it doubles as the send target).
///
/// Single source of truth shared between:
/// - Config validation (warn the user when their `channel_id` binding targets
///   an adapter that doesn't populate `ctx.channel_id`).
/// - `ChannelMessage::channel_id()` in `openfang-channels::types` (routing-time
///   accessor that reads from this list to decide where to source the ID).
///
/// Adapters not listed fall back to `metadata["channel_id"]` if present, then
/// `None`. Hybrid adapters whose `platform_id` flips between channel and user
/// based on `is_group` (IRC, Zulip) are intentionally excluded — a single
/// channel-scoped binding would silently match DMs.
///
/// Compared against the lowercased `channel` string from `BindingMatchRule`
/// or from `channel_type_str()` at routing time.
pub const CHANNELS_WITH_PLATFORM_ID_AS_CHANNEL: &[&str] = &[
    "discord",
    "slack",
    "telegram",
    "matrix",
    "mattermost",
    "teams",
    "webex",
    "rocketchat",
    "nextcloud",
    "pumble",
    "revolt",
    "guilded",
    "feishu",
    // Feishu Intl region emits `Custom("lark")` from `feishu.rs` (region.as_str()
    // returns "lark" when configured for international). Listed alongside
    // "feishu" so both regional spellings resolve identically at routing and
    // validation time.
    "lark",
    "keybase",
    "google_chat",
    "line",
    "twist",
    "flock",
    "twitch",
];

/// Match rule for agent bindings. All specified (non-None) fields must match.
///
/// `#[serde(deny_unknown_fields)]` is intentional: a typo like `channnel_id` or
/// `chan_id` would otherwise be silently dropped, producing a wide-open binding
/// that matches every message. Failing loudly at config load is the safer default.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BindingMatchRule {
    /// Channel type (e.g., "discord", "telegram", "slack").
    #[serde(default)]
    pub channel: Option<String>,
    /// Specific account/bot ID within the channel.
    #[serde(default)]
    pub account_id: Option<String>,
    /// Peer/user ID. Matches `BindingContext::peer_id`, which the bridge
    /// populates from `ChannelMessage::sender_user_id()` — i.e. the platform's
    /// *user* identity (Discord user ID, Slack user ID, etc.).
    ///
    /// Note: the legacy `AgentRouter::resolve()` entry point (kept for tests
    /// and any caller without bridge context) builds a synthetic context
    /// where `peer_id` is filled from the raw `platform_user_id` argument. On
    /// adapters that overload `platform_id` as the channel ID (Discord, Slack,
    /// …), passing those callers a channel-scoped value will match here. New
    /// code should route through `resolve_with_context` and a bridge-built
    /// `BindingContext`. For platform-native channel/conversation matching,
    /// use `channel_id` instead.
    #[serde(default)]
    pub peer_id: Option<String>,
    /// Guild/server ID (Discord/Slack).
    #[serde(default)]
    pub guild_id: Option<String>,
    /// Channel/conversation ID — the per-channel routing dimension.
    /// On Discord this is the channel/thread ID; on Slack it is the conversation
    /// ID (`C…`/`D…`/`G…`); on Telegram it is the chat ID; on IRC it is the
    /// channel name. Bridges populate this from the message's channel/conversation
    /// identifier so bindings can route by room independent of which user posted.
    /// Pair with `channel` to disambiguate across platforms (channel IDs are
    /// not portable).
    #[serde(default)]
    pub channel_id: Option<String>,
    /// Role-based routing (user must have at least one).
    #[serde(default)]
    pub roles: Vec<String>,
}

impl BindingMatchRule {
    /// Calculate specificity score for binding priority ordering.
    /// Higher = more specific = checked first.
    ///
    /// Weights: peer_id and channel_id are both 8 so a binding that combines
    /// both (a specific user in a specific room) cleanly outranks either alone.
    pub fn specificity(&self) -> u32 {
        let mut score = 0u32;
        if self.peer_id.is_some() {
            score += 8;
        }
        if self.channel_id.is_some() {
            score += 8;
        }
        if self.guild_id.is_some() {
            score += 4;
        }
        if !self.roles.is_empty() {
            score += 2;
        }
        if self.account_id.is_some() {
            score += 2;
        }
        if self.channel.is_some() {
            score += 1;
        }
        score
    }
}

impl BindingMatchRule {
    /// ANAI-125: render this rule as a `surface_to` route
    /// (`"<channel>:<recipient>"`) — the exact `(adapter, recipient)` pair the
    /// daemon's async-reply surfacing (`surface_reply_to_channel`) splits on.
    ///
    /// Used to default an `agent_send_async` surfacing route to the
    /// originator's OWN home channel. Requires a `channel` AND a concrete
    /// recipient — `channel_id` (a room post) preferred, else `peer_id` (a DM).
    /// `None` when either is absent: there is nothing concrete to post to, so
    /// the wake stays pure fire-and-forget.
    pub fn surface_route(&self) -> Option<String> {
        let channel = self.channel.as_deref()?;
        let recipient = self.channel_id.as_deref().or(self.peer_id.as_deref())?;
        Some(format!("{channel}:{recipient}"))
    }
}

/// Broadcast config — send same message to multiple agents.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BroadcastConfig {
    /// Broadcast strategy.
    pub strategy: BroadcastStrategy,
    /// Map of peer_id -> list of agent names to receive the message.
    pub routes: HashMap<String, Vec<String>>,
}

/// Broadcast delivery strategy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BroadcastStrategy {
    /// Send to all agents simultaneously.
    #[default]
    Parallel,
    /// Send to agents one at a time in order.
    Sequential,
}

/// Auto-reply engine configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoReplyConfig {
    /// Enable auto-reply engine. Default: false.
    pub enabled: bool,
    /// Max concurrent auto-reply tasks. Default: 3.
    pub max_concurrent: usize,
    /// Default timeout per reply in seconds. Default: 120.
    pub timeout_secs: u64,
    /// Patterns that suppress auto-reply (e.g., "/stop", "/pause").
    pub suppress_patterns: Vec<String>,
}

impl Default for AutoReplyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_concurrent: 3,
            timeout_secs: 120,
            suppress_patterns: vec!["/stop".to_string(), "/pause".to_string()],
        }
    }
}

/// Canvas (Agent-to-UI) configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CanvasConfig {
    /// Enable canvas tool. Default: false.
    pub enabled: bool,
    /// Max HTML size in bytes. Default: 512KB.
    pub max_html_bytes: usize,
    /// Allowed HTML tags (empty = all safe tags allowed).
    #[serde(default)]
    pub allowed_tags: Vec<String>,
}

impl Default for CanvasConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_html_bytes: 512 * 1024,
            allowed_tags: Vec::new(),
        }
    }
}

/// Per-tier filesystem access level for a path rule.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FileAccessTier {
    /// No access: file_read / file_list / file_write / apply_patch /
    /// create_directory are all rejected for matching paths.
    Deny,
    /// Read-only: file_read and file_list allowed; mutating verbs rejected.
    Read,
    /// Full read + write.
    Write,
    /// Gated: route through the human-approval surface before allowing.
    /// Fail-closed (== Deny) when the approval surface is unavailable.
    #[default]
    Prompt,
}

impl FileAccessTier {
    /// Restrictiveness rank — higher means less access. Used to pick the more
    /// restrictive of two tiers when imposing a hard floor (F2).
    const fn restrictiveness(self) -> u8 {
        match self {
            Self::Write => 0,
            Self::Read => 1,
            Self::Prompt => 2,
            Self::Deny => 3,
        }
    }

    /// Return the more restrictive (lower-access) of `self` and `other`.
    #[must_use]
    pub fn floor(self, other: Self) -> Self {
        if other.restrictiveness() > self.restrictiveness() {
            other
        } else {
            self
        }
    }
}

/// Expand a leading `~` (`~` or `~/...`) in a file-rule path against the user's
/// home directory, turning it into an absolute path. Done once at load time
/// (see [`deserialize_tilde_path`]) so the longest-prefix matcher in
/// [`FilePolicy::own_tier_for`] compares an absolute rule against canonical
/// targets instead of silently joining `~` onto the workspace root — the cause
/// of grants like `path = "~/work"` never matching under `default_tier = deny`.
///
/// Only a *leading* tilde is special; `~user` and embedded tildes are left
/// untouched (no shell-style user lookup). When the home directory cannot be
/// resolved the path is returned unchanged.
fn expand_tilde(path: &str) -> String {
    expand_tilde_with(path, dirs::home_dir())
}

/// Pure core of [`expand_tilde`] with an injectable home dir for testing.
fn expand_tilde_with(path: &str, home: Option<PathBuf>) -> String {
    let Some(home) = home else {
        return path.to_string();
    };
    if path == "~" {
        return home.to_string_lossy().into_owned();
    }
    match path.strip_prefix("~/") {
        Some(rest) => home.join(rest).to_string_lossy().into_owned(),
        None => path.to_string(),
    }
}

/// Serde hook: expand a leading `~` in a [`FileRule`] path during
/// deserialization. Option B — normalize once at load time rather than at every
/// match — so a config like `path = "~/work"` becomes an absolute prefix the
/// matcher can actually hit.
fn deserialize_tilde_path<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    Ok(expand_tilde(&raw))
}

/// One filesystem path rule: a path prefix and the access tier granted to it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FileRule {
    /// Path prefix. Relative entries resolve against the agent's workspace
    /// root at match time; absolute entries match canonical absolute paths.
    /// A leading `~` is expanded to the user's home directory at load time.
    #[serde(deserialize_with = "deserialize_tilde_path")]
    pub path: String,
    /// Access tier for paths under `path`.
    pub tier: FileAccessTier,
}

/// Filesystem access policy. Mirrors `ExecPolicy`'s config ergonomics.
///
/// When `enabled` is false (the default) the policy is inert and the legacy
/// workspace clamp applies — existing agents are unaffected. When enabled, the
/// clamp is replaced by longest-prefix tier evaluation against the resolved
/// canonical path; an absolute, non-overridable sensitive-path floor still
/// runs first and always wins.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct FilePolicy {
    /// Opt-in switch. False => inert (legacy workspace clamp), byte-for-byte.
    pub enabled: bool,
    /// Tier for any path not matched by a rule. Defaults to `Deny`
    /// (fail-closed) so an enabled policy never silently widens.
    pub default_tier: FileAccessTier,
    /// Path rules. Longest matching `path` prefix wins (not file order).
    pub rules: Vec<FileRule>,
    /// Runtime-resolved global floor (F2). When set, this policy may only
    /// *narrow* access relative to the floor — never widen past it. Populated
    /// by the kernel at spawn/restart from the global `[file_policy]`; never
    /// serialized, and re-derived from current config on every boot.
    #[serde(skip)]
    floor: Option<Box<FilePolicy>>,
}

impl Default for FilePolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            default_tier: FileAccessTier::Deny,
            rules: Vec::new(),
            floor: None,
        }
    }
}

impl FilePolicy {
    /// Construct a policy from its public configuration. No floor is attached;
    /// the kernel attaches one at spawn/restart via [`Self::resolve_under_floor`].
    #[must_use]
    pub fn new(enabled: bool, default_tier: FileAccessTier, rules: Vec<FileRule>) -> Self {
        Self {
            enabled,
            default_tier,
            rules,
            floor: None,
        }
    }

    /// Longest-prefix tier match for `canon_path`, capped by any hard floor.
    ///
    /// Evaluates this policy's own rules and, when a global floor is attached
    /// (F2), returns the *more restrictive* of the two — a per-agent policy can
    /// only narrow access, never widen past the floor. A disabled policy
    /// imposes no cap of its own and defers entirely to its floor.
    pub fn tier_for(
        &self,
        canon_path: &std::path::Path,
        canon_workspace_root: &std::path::Path,
    ) -> FileAccessTier {
        let own = if self.enabled {
            self.own_tier_for(canon_path, canon_workspace_root)
        } else {
            FileAccessTier::Write
        };
        match &self.floor {
            Some(floor) => own.floor(floor.tier_for(canon_path, canon_workspace_root)),
            None => own,
        }
    }

    /// True when this policy (or its floor) must be enforced rather than
    /// falling back to the legacy workspace clamp.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.enabled || self.floor.as_ref().is_some_and(|f| f.enabled)
    }

    /// Attach `floor` as a hard floor beneath this override. A disabled floor
    /// imposes no constraint and is dropped.
    #[must_use]
    pub fn with_floor(mut self, floor: FilePolicy) -> Self {
        if floor.enabled {
            self.floor = Some(Box::new(floor));
        }
        self
    }

    /// Resolve the effective in-memory policy for an agent: the global
    /// `[file_policy]` is a hard floor beneath the agent's optional manifest
    /// override. With no override the global applies wholesale; with one, the
    /// override may only narrow it (F2).
    #[must_use]
    pub fn resolve_under_floor(
        global: &FilePolicy,
        manifest_override: Option<FilePolicy>,
    ) -> FilePolicy {
        match manifest_override {
            None => global.clone(),
            Some(ov) => ov.with_floor(global.clone()),
        }
    }

    /// Raw longest-prefix match against this policy's own rules (no floor).
    /// Relative rule paths resolve against `canon_workspace_root`; absolute
    /// rule paths match as-is. Returns `default_tier` when no rule matches.
    fn own_tier_for(
        &self,
        canon_path: &std::path::Path,
        canon_workspace_root: &std::path::Path,
    ) -> FileAccessTier {
        let mut best: Option<(usize, FileAccessTier)> = None;
        for rule in &self.rules {
            let rule_path = std::path::Path::new(&rule.path);
            let resolved = if rule_path.is_absolute() {
                rule_path.to_path_buf()
            } else if rule.path.is_empty() || rule.path == "." {
                canon_workspace_root.to_path_buf()
            } else {
                canon_workspace_root.join(rule_path)
            };
            if canon_path.starts_with(&resolved) {
                let len = resolved.as_os_str().len();
                if best.is_none_or(|(blen, _)| len > blen) {
                    best = Some((len, rule.tier));
                }
            }
        }
        best.map_or(self.default_tier, |(_, t)| t)
    }
}

/// Shell/exec security mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExecSecurityMode {
    /// Block all shell execution.
    #[serde(alias = "none", alias = "disabled")]
    Deny,
    /// Only allow commands in safe_bins or allowed_commands.
    #[default]
    #[serde(alias = "restricted")]
    Allowlist,
    /// Allow all commands (unsafe, dev only).
    #[serde(alias = "allow", alias = "all", alias = "unrestricted")]
    Full,
}

/// Shell/exec security policy.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ExecPolicy {
    /// Security mode: "deny" blocks all, "allowlist" only allows listed,
    /// "full" allows all (unsafe, dev only).
    pub mode: ExecSecurityMode,
    /// Commands that bypass allowlist (stdin-only utilities).
    ///
    /// Global-only by convention: declare this once in `config.toml`. An
    /// empty list in an *agent* manifest means "unspecified" and inherits the
    /// global list (see [`ExecPolicy::merged_over`]), which is why empty lists
    /// are omitted on serialize rather than written back as `[]`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub safe_bins: Vec<String>,
    /// Global command allowlist (when mode = allowlist).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub allowed_commands: Vec<String>,
    /// Per-agent commands that are AUTO-APPROVED by the gate (no prompt) in
    /// allowlist mode. Like `safe_bins` (the global "inherently safe" list)
    /// but scoped to this agent: a base here suppresses the approval prompt
    /// AND satisfies the allowlist wall.
    ///
    /// Agent-only by convention: declare this in `agent.toml`, never in the
    /// global `config.toml`, where it would apply to exactly the agents that
    /// have no `[exec_policy]` table. A global one is ignored and warned
    /// about at boot. Note this is not *weaker* than `safe_bins` — the split
    /// is about scope (fleet-wide vs per-agent), not trust level.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub trusted_commands: Vec<String>,
    /// Per-agent command prefixes that skip the gatekeeper judge, matched
    /// word by word (see [`crate::path_facts::matches_trusted_invocation`]).
    /// Example: `["npx wrangler deploy", "npx wrangler deployments"]`.
    ///
    /// Only for commands that are already auto-approved through
    /// `trusted_commands` or `safe_bins` but would be sent to the judge
    /// because they run code the gate cannot read (`npx` runs a package).
    /// A match skips that judge review and nothing else: the hard floor
    /// still runs first, so a matching command that writes RULES.md or
    /// `config.toml` still prompts a human.
    ///
    /// A listed command is not vouched for. `npx wrangler deploy` runs
    /// whatever `wrangler.toml` and the build step tell it to; the entry only
    /// says the judge need not read it first.
    /// In practice an entry lets this agent run code it wrote, with no judge,
    /// whenever it can write the working directory, the `--prefix` tree or
    /// the config the command reads. A command line that names `~/.openfang`
    /// still goes to the judge.
    ///
    /// Entries whose program is an interpreter or script file (`python3
    /// build.py`, `sh x.sh`) are ignored; only launchers such as `npx` count.
    ///
    /// Agent-only, like `trusted_commands`: ignored in the global
    /// `config.toml`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub trusted_invocations: Vec<String>,
    /// Max execution timeout in seconds. Default: 30.
    pub timeout_secs: u64,
    /// Max output size in bytes. Default: 100KB.
    pub max_output_bytes: usize,
    /// No-output idle timeout in seconds. When > 0, kills processes that
    /// produce no stdout/stderr output for this duration. Default: 30.
    #[serde(default = "default_no_output_timeout")]
    pub no_output_timeout_secs: u64,
    /// Environment variables to forward from the OpenFang process into
    /// `shell_exec` subprocesses.
    ///
    /// By default, subprocesses run with `env_clear()` and only receive a
    /// minimal safe set (PATH, HOME, TMPDIR, LANG, TERM, etc. — see
    /// `subprocess_sandbox::SAFE_ENV_VARS`). Anything else — including
    /// user-defined variables present in the container/host environment —
    /// is stripped. This list lets operators explicitly re-add specific
    /// variables to the subprocess environment.
    ///
    /// Each entry is an env var name. A single entry of `"*"` forwards
    /// every variable present in the parent process. Use with care — `*`
    /// will leak API keys and other secrets into child processes.
    ///
    /// Aliases `env_passthrough` and `env_allowlist` are accepted for
    /// backwards compatibility with users who configured these names
    /// before the field existed (issue #1169).
    #[serde(
        default,
        alias = "env_passthrough",
        alias = "env_allowlist",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub shell_env_passthrough: Vec<String>,
}

fn default_no_output_timeout() -> u64 {
    30
}

impl Default for ExecPolicy {
    fn default() -> Self {
        Self {
            mode: ExecSecurityMode::default(),
            safe_bins: vec![
                "sleep", "true", "false", "cat", "sort", "uniq", "cut", "tr", "head", "tail", "wc",
                "date", "echo", "printf", "basename", "dirname", "pwd", "env",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            allowed_commands: Vec::new(),
            trusted_commands: Vec::new(),
            trusted_invocations: Vec::new(),
            timeout_secs: 30,
            max_output_bytes: 100 * 1024,
            no_output_timeout_secs: default_no_output_timeout(),
            shell_env_passthrough: Vec::new(),
        }
    }
}

impl ExecPolicy {
    /// Merge this per-agent override *over* `global`, field by field.
    ///
    /// Convention: `safe_bins` is a **global** list, declared once in
    /// `config.toml`; `trusted_commands` is **per-agent**, declared only in
    /// `agent.toml`. For that split to be safe the resolution has to be a
    /// merge rather than a whole-struct replace — otherwise a manifest that
    /// declares `[exec_policy]` to set `mode` and nothing else falls back to
    /// the hardcoded [`Default`] bins and silently loses `ls`, `grep`, `rg`,
    /// `jq`, `ps`, `stat` and `diff`, with no error and one denial at a time.
    ///
    /// Field by field:
    /// - `mode` — hard override. This is the field the per-agent table exists
    ///   for, and narrowing it is the fail-closed direction.
    /// - `safe_bins`, `allowed_commands` — empty in the override means
    ///   "unspecified" and inherits the global list; a non-empty list replaces
    ///   it wholesale. The cost of that encoding is that an agent cannot
    ///   express "empty safe_bins" — nothing does, and `mode = "none"` says
    ///   the same thing more clearly.
    /// - `trusted_commands` — taken from the override only, never inherited.
    ///   A global `trusted_commands` has no well-defined scope under the
    ///   convention (it would apply to exactly the agents with no
    ///   `[exec_policy]` table) and is ignored; the kernel warns at boot.
    /// - `timeout_secs`, `max_output_bytes`, `no_output_timeout_secs`,
    ///   `shell_env_passthrough` — override as-is, no inheritance. The scalars
    ///   have meaningful non-sentinel defaults, so "unspecified" is not
    ///   distinguishable from "explicitly set to the default"; and
    ///   `shell_env_passthrough` is a secret-leak surface where empty is a
    ///   deliberate, safe value rather than a blank to be filled in.
    ///
    /// Note this is *not* the `FilePolicy` floor relationship: exec inherits
    /// unspecified lists downward, it does not cap the override upward.
    #[must_use]
    pub fn merged_over(&self, global: &ExecPolicy) -> ExecPolicy {
        ExecPolicy {
            mode: self.mode,
            safe_bins: if self.safe_bins.is_empty() {
                global.safe_bins.clone()
            } else {
                self.safe_bins.clone()
            },
            allowed_commands: if self.allowed_commands.is_empty() {
                global.allowed_commands.clone()
            } else {
                self.allowed_commands.clone()
            },
            trusted_commands: self.trusted_commands.clone(),
            trusted_invocations: self.trusted_invocations.clone(),
            timeout_secs: self.timeout_secs,
            max_output_bytes: self.max_output_bytes,
            no_output_timeout_secs: self.no_output_timeout_secs,
            shell_env_passthrough: self.shell_env_passthrough.clone(),
        }
    }

    /// Resolve the effective in-memory exec policy for an agent: the agent's
    /// optional manifest `[exec_policy]` merged over the global one.
    ///
    /// With no override the global applies wholesale, minus
    /// `trusted_commands` (see [`Self::merged_over`]). Mirrors
    /// [`FilePolicy::resolve_under_floor`]'s call shape so the two resolution
    /// sites in the kernel read the same way.
    #[must_use]
    pub fn resolve_over_global(
        global: &ExecPolicy,
        manifest_override: Option<ExecPolicy>,
    ) -> ExecPolicy {
        match manifest_override {
            None => ExecPolicy {
                trusted_commands: Vec::new(),
                trusted_invocations: Vec::new(),
                ..global.clone()
            },
            Some(ov) => ov.merged_over(global),
        }
    }

    /// True when this policy declares `trusted_commands` in a position where
    /// the convention gives them no scope — i.e. in the global
    /// `config.toml`. Callers warn; the field is ignored either way.
    #[must_use]
    pub fn declares_misplaced_trusted_commands(&self) -> bool {
        !self.trusted_commands.is_empty() || !self.trusted_invocations.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Gap 2: No-output idle timeout for subprocess sandbox
// ---------------------------------------------------------------------------

/// Reason a subprocess was terminated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerminationReason {
    /// Process exited normally.
    Exited(i32),
    /// Absolute timeout exceeded.
    AbsoluteTimeout,
    /// No output timeout exceeded.
    NoOutputTimeout,
}

// ---------------------------------------------------------------------------
// Gap 3: Auth profile rotation — multi-key per provider
// ---------------------------------------------------------------------------

/// A named authentication profile for a provider.
///
/// Multiple profiles can be configured per provider to enable key rotation
/// when one key gets rate-limited or has billing issues.
#[derive(Clone, Serialize, Deserialize)]
pub struct AuthProfile {
    /// Profile name (e.g., "primary", "secondary").
    pub name: String,
    /// Environment variable holding the API key.
    pub api_key_env: String,
    /// Priority (lower = preferred). Default: 0.
    #[serde(default)]
    pub priority: u32,
}

/// SECURITY: Custom Debug impl redacts env var name.
impl std::fmt::Debug for AuthProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthProfile")
            .field("name", &self.name)
            .field("api_key_env", &"<redacted>")
            .field("priority", &self.priority)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Gap 5: Docker sandbox maturity
// ---------------------------------------------------------------------------

/// Docker sandbox activation mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DockerSandboxMode {
    /// Docker sandbox disabled.
    #[default]
    Off,
    /// Only use Docker for non-main agents.
    NonMain,
    /// Use Docker for all agents.
    All,
}

/// Docker container lifecycle scope.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DockerScope {
    /// Container per session (destroyed when session ends).
    #[default]
    Session,
    /// Container per agent (reused across sessions).
    Agent,
    /// Shared container pool.
    Shared,
}

// ---------------------------------------------------------------------------
// Gap 6: Typing indicator modes
// ---------------------------------------------------------------------------

/// Typing indicator behavior mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TypingMode {
    /// Send typing indicator immediately on message receipt (default).
    #[default]
    Instant,
    /// Send typing indicator only when first text delta arrives.
    Message,
    /// Send typing indicator only during LLM reasoning.
    Thinking,
    /// Never send typing indicators.
    Never,
}

// ---------------------------------------------------------------------------
// Gap 7: Thinking level support
// ---------------------------------------------------------------------------

/// Extended thinking configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ThinkingConfig {
    /// Maximum tokens for thinking (budget).
    pub budget_tokens: u32,
    /// Whether to stream thinking tokens to the client.
    pub stream_thinking: bool,
}

impl Default for ThinkingConfig {
    fn default() -> Self {
        Self {
            budget_tokens: 10_000,
            stream_thinking: false,
        }
    }
}

/// Top-level kernel configuration.
///
/// `deny_unknown_fields` is intentionally *not* applied here. Strict-field
/// validation is scoped to bindings (`AgentBinding` + `BindingMatchRule`),
/// where silent no-op routing is the failure mode worth catching loudly.
/// Adding it to the top-level kernel struct would also reject forward-compat
/// keys, downstream-fork-only keys, and "I'm trying out a future field early"
/// workflows — a wider behavior change than this PR's mandate. If we want it
/// later, it ships as its own decision.
#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KernelConfig {
    /// OpenFang home directory (default: ~/.openfang).
    pub home_dir: PathBuf,
    /// Data directory for databases (default: ~/.openfang/data).
    pub data_dir: PathBuf,
    /// Log level (trace, debug, info, warn, error).
    pub log_level: String,
    /// API listen address (e.g., "0.0.0.0:4200").
    #[serde(alias = "listen_addr")]
    pub api_listen: String,
    /// Whether to enable the OFP network layer.
    pub network_enabled: bool,
    /// Default LLM provider configuration.
    pub default_model: DefaultModelConfig,
    /// Global model override — the fleet-flip knob.
    ///
    /// When `Some`, the kernel forces **every** agent onto this
    /// provider/model at spawn, regardless of the agent's own
    /// `[model]` block. Unlike `default_model` (which only fills in
    /// agents that left provider/model as empty/"default"), this
    /// overrides agents that explicitly chose a non-default provider
    /// too. Set `[model_override]` in `config.toml` during a provider
    /// outage to swing the whole fleet onto a backup provider, then
    /// remove it to revert — hot-reloadable, no daemon bounce.
    #[serde(default)]
    pub model_override: Option<DefaultModelConfig>,
    /// Memory substrate configuration.
    pub memory: MemoryConfig,
    /// Network configuration.
    pub network: NetworkConfig,
    /// Channel bridge configuration (Telegram, etc.).
    pub channels: ChannelsConfig,
    /// API authentication key. When set, all API endpoints (except /api/health)
    /// require a `Authorization: Bearer <key>` header.
    /// If empty, the API is unauthenticated (local development only).
    pub api_key: String,
    /// Kernel operating mode (stable, default, dev).
    #[serde(default)]
    pub mode: KernelMode,
    /// Language/locale for CLI and messages (default: "en").
    #[serde(default = "default_language")]
    pub language: String,
    /// User configurations for RBAC multi-user support.
    #[serde(default)]
    pub users: Vec<UserConfig>,
    /// MCP server configurations for external tool integration.
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfigEntry>,
    /// A2A (Agent-to-Agent) protocol configuration.
    #[serde(default)]
    pub a2a: Option<A2aConfig>,
    /// Usage footer mode (what to show after each response).
    #[serde(default)]
    pub usage_footer: UsageFooterMode,
    /// Web tools configuration (search + fetch).
    #[serde(default)]
    pub web: WebConfig,
    /// Fallback providers tried in order if the primary fails.
    /// Configure in config.toml as `[[fallback_providers]]`.
    #[serde(default)]
    pub fallback_providers: Vec<FallbackProviderConfig>,
    /// Browser automation configuration.
    #[serde(default)]
    pub browser: BrowserConfig,
    /// Extensions & integrations configuration.
    #[serde(default)]
    pub extensions: ExtensionsConfig,
    /// Credential vault configuration.
    #[serde(default)]
    pub vault: VaultConfig,
    /// Root directory for agent workspaces. Default: `~/.openfang/workspaces`
    #[serde(default)]
    pub workspaces_dir: Option<PathBuf>,
    /// Media understanding configuration.
    #[serde(default)]
    pub media: crate::media::MediaConfig,
    /// Link understanding configuration.
    #[serde(default)]
    pub links: crate::media::LinkConfig,
    /// Config hot-reload settings.
    #[serde(default)]
    pub reload: ReloadConfig,
    /// Webhook trigger configuration (external event injection).
    #[serde(default)]
    pub webhook_triggers: Option<WebhookTriggerConfig>,
    /// Execution approval policy.
    #[serde(default, alias = "approval_policy")]
    pub approval: crate::approval::ApprovalPolicy,
    /// ANAI-154: LLM approval gatekeeper (layer 3.5). Ships disabled; see
    /// [`crate::gatekeeper::GatekeeperConfig::enabled`].
    #[serde(default)]
    pub gatekeeper: crate::gatekeeper::GatekeeperConfig,
    /// Where to post problems only the host operator can fix (e.g. an
    /// expired Claude Code login). Off unless both fields are set. Read at
    /// daemon start.
    #[serde(default)]
    pub operator_alerts: OperatorAlertsConfig,
    /// Cron scheduler max total jobs across all agents. Default: 500.
    #[serde(default = "default_max_cron_jobs")]
    pub max_cron_jobs: usize,
    /// Config include files — loaded and deep-merged before the root config.
    /// Paths are relative to the root config file's directory.
    /// Security: absolute paths and `..` components are rejected.
    #[serde(default)]
    pub include: Vec<String>,
    /// Shell/exec security policy.
    #[serde(default)]
    pub exec_policy: ExecPolicy,
    /// Filesystem access policy (path-tier governance).
    #[serde(default)]
    pub file_policy: FilePolicy,
    /// Agent bindings for multi-account routing.
    #[serde(default)]
    pub bindings: Vec<AgentBinding>,
    /// Broadcast routing configuration.
    #[serde(default)]
    pub broadcast: BroadcastConfig,
    /// Auto-reply background engine configuration.
    #[serde(default)]
    pub auto_reply: AutoReplyConfig,
    /// Canvas (A2UI) configuration.
    #[serde(default)]
    pub canvas: CanvasConfig,
    /// Text-to-speech configuration.
    #[serde(default)]
    pub tts: TtsConfig,
    /// Docker container sandbox configuration.
    #[serde(default)]
    pub docker: DockerSandboxConfig,
    /// Device pairing configuration.
    #[serde(default)]
    pub pairing: PairingConfig,
    /// Auth profiles for key rotation (provider name → profiles).
    #[serde(default)]
    pub auth_profiles: HashMap<String, Vec<AuthProfile>>,
    /// Extended thinking configuration.
    #[serde(default)]
    pub thinking: Option<ThinkingConfig>,
    /// Global spending budget configuration.
    #[serde(default)]
    pub budget: BudgetConfig,
    /// Provider base URL overrides (provider ID → custom base URL).
    /// e.g. `ollama = "http://192.168.1.100:11434/v1"`
    #[serde(default)]
    pub provider_urls: HashMap<String, String>,
    /// Provider API key env var overrides (provider ID → env var name).
    /// For custom/unknown providers, maps the provider name to the environment
    /// variable holding the API key. e.g. `nvidia = "NVIDIA_API_KEY"`.
    /// If not set, the convention `{PROVIDER_UPPER}_API_KEY` is used automatically.
    #[serde(default)]
    pub provider_api_keys: HashMap<String, String>,
    /// OAuth client ID overrides for PKCE flows.
    #[serde(default)]
    pub oauth: OAuthConfig,
    /// Dashboard authentication (username/password login).
    #[serde(default)]
    pub auth: AuthConfig,
    /// Directory for auto-loading workflow JSON files on startup.
    /// Defaults to `~/.openfang/workflows`. Set to empty string to disable.
    #[serde(default)]
    pub workflows_dir: Option<PathBuf>,
    /// Heartbeat monitor settings.
    #[serde(default)]
    pub heartbeat: HeartbeatSettings,
    /// Turn-watchdog ceilings (LLM-call and MCP-tool timeouts).
    #[serde(default)]
    pub watchdog: WatchdogConfig,
    /// Agent-wake emission limits (`agent_send_async` amplification bounds).
    #[serde(default)]
    pub agent_wake: AgentWakeConfig,
    /// Async-reply deadline bounds (the sender-supplied `timeout` on
    /// `agent_send_async`, ANAI-201).
    #[serde(default)]
    pub async_reply: AsyncReplyConfig,
    /// Agent-to-agent messaging switches (`[agent_messaging]`, ANAI-307).
    #[serde(default)]
    pub agent_messaging: AgentMessagingConfig,
    /// Rate limit on recipient-less `channel_send` progress posts
    /// (`[progress_updates]`).
    #[serde(default)]
    pub progress_updates: ProgressUpdatesConfig,
    /// `file_convert` spawn-timeout policy (`[convert]`, ANAI-286). Operator
    /// policy; the per-recipe value lives next to the recipe in
    /// `convert/recipes.toml`.
    #[serde(default)]
    pub convert: ConvertConfig,
    /// Per-skill runtime config (from `[skills.<skill-name>]` sections).
    ///
    /// When a skill declares a `config:` section in its SKILL.md frontmatter,
    /// the loader resolves each variable via:
    /// 1. this map (outer key = skill name, inner key = var name),
    /// 2. env var named by the var's `env` field,
    /// 3. the var's `default`.
    ///
    /// Example `~/.openfang/config.toml`:
    /// ```toml
    /// [skills.github-repo-helper]
    /// github_token = "ghp_..."
    /// default_branch = "develop"
    /// ```
    #[serde(default)]
    pub skills: HashMap<String, HashMap<String, String>>,
    /// Per-turn context envelope settings ([turn_context], ANAI-128). Global,
    /// installed at boot via `crate::turn_context::install`.
    #[serde(default)]
    pub turn_context: TurnContextConfig,
    /// Context-window policy ([context], ANAI-260). Global, installed at boot
    /// via `openfang_runtime::compactor::install_working_set_ratio`.
    #[serde(default)]
    pub context: ContextConfig,
    /// How long a tier-3 fact is believed before it is marked for
    /// re-verification ([fact_staleness], ANAI-259). Global, installed at boot
    /// via `openfang_memory::staleness::install_policy`.
    #[serde(default)]
    pub fact_staleness: FactStalenessConfig,
    /// Kind-aware recall ranking ([recall], ANAI-233). Global, installed at
    /// boot via `openfang_memory::ranking::install_weights`.
    #[serde(default)]
    pub recall: RecallConfig,
}

/// Per-turn context envelope settings exposed in the `[turn_context]` config
/// section (ANAI-128). Global, not per-agent: the kernel installs these once at
/// boot via [`crate::turn_context::install`] and the runtime resolves them
/// through that module without threading a config handle through the agent-loop
/// signature (which would ripple across ~15 call/test sites).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TurnContextConfig {
    /// Master switch. When true, an ambient `<turn_context>` block (time,
    /// speaker, presence deltas) is injected as a user-role message ahead of
    /// each turn's real inbound. Default: true.
    pub enabled: bool,
    /// Whether to render the multi-actor `recently_present` roster line — the
    /// most novel signal, so it ships OFF and toggles independently of the
    /// master switch. Default: false.
    pub roster: bool,
    /// Max actors listed in the roster line (most-recent-first). Default: 5.
    pub roster_limit: usize,
}

impl Default for TurnContextConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            roster: false,
            roster_limit: 5,
        }
    }
}

/// Turn-watchdog ceilings exposed in the `[watchdog]` config section.
///
/// Runtime reads go through `openfang_types::watchdog::{llm_call_timeout_secs,
/// mcp_tool_timeout_secs}`, which layer env-var overrides on top of whatever the
/// kernel installs from this section at boot.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WatchdogConfig {
    /// Ceiling, in seconds, for a single LLM `complete`/`stream` call before the
    /// turn watchdog aborts it as a provider stall. Default: 240. Clamped up to a
    /// 30s floor at read time. Raise for slow local inference (vLLM on old GPUs).
    pub llm_call_timeout_secs: u64,
    /// Ceiling, in seconds, for a single MCP tool call. Default: 120. Set to `0`
    /// to disable (unbounded). Remote SSE transports can wedge differently than
    /// local tools, so they get their own knob.
    pub mcp_tool_timeout_secs: u64,
    /// Idle window, in seconds, between events on a *streaming* LLM call before
    /// the turn watchdog aborts it as a provider stall. Default: 180. Resets on
    /// every event, so it distinguishes a slow-but-alive turn from a dead one
    /// (ANAI-114). Clamped up to a 30s floor at read time.
    pub stream_idle_timeout_secs: u64,
}

impl Default for WatchdogConfig {
    fn default() -> Self {
        Self {
            llm_call_timeout_secs: crate::watchdog::LLM_CALL_TIMEOUT_SECS,
            mcp_tool_timeout_secs: crate::watchdog::MCP_TOOL_TIMEOUT_SECS,
            stream_idle_timeout_secs: crate::watchdog::STREAM_IDLE_TIMEOUT_SECS,
        }
    }
}

/// Agent-wake emission limits exposed in the `[agent_wake]` config section
/// (ANAI-111). Bounds `agent_send_async` amplification along three axes.
///
/// Runtime reads go through
/// `openfang_types::agent_wake::{emit_max, tree_budget_max, window_secs,
/// max_inflight}`, which layer env-var overrides on top of whatever the kernel
/// installs from this section at boot. Each value is clamped up to a floor of
/// `1` at read time, so a `0` can never deadlock wake dispatch.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentWakeConfig {
    /// Aggregate cross-tree wake-emission ceiling per `window_secs`. Default:
    /// 120. The coarse fleet-wide backstop; only ever refuses.
    pub emit_max: usize,
    /// Per-tree (per-lineage-root) wake-emission budget per `window_secs`.
    /// Default: 40. Stops one runaway ring/fan-out without touching healthy
    /// trees.
    pub tree_budget_max: usize,
    /// Sliding-window width, in seconds, shared by both counters. Default: 60.
    pub window_secs: u64,
    /// Max concurrently in-flight woken agent loops in the wake-consumer.
    /// Default: 8. Bounds concurrency/memory amplification of dispatch.
    pub max_inflight: usize,
    /// Max concurrently in-flight woken agent loops attributable to one caller
    /// (`created_by`), enforced at wake-claim (ANAI-104). Default: 4. Restores
    /// per-caller backpressure that async dispatch removed, so one caller cannot
    /// monopolize the fleet-wide `max_inflight` budget.
    pub per_caller_max: usize,
    /// Seconds a wake may sit `in_progress` before the kernel's stale-wake
    /// reaper fails it closed and frees the caller's slot (ANAI-147). Default:
    /// 3600. Set well above the longest legitimate woken turn — reaping a LIVE
    /// loop frees its per-caller slot while it still runs.
    pub stale_wake_secs: u64,
}

impl Default for AgentWakeConfig {
    fn default() -> Self {
        Self {
            emit_max: crate::agent_wake::WAKE_EMIT_MAX,
            tree_budget_max: crate::agent_wake::WAKE_TREE_BUDGET_MAX,
            window_secs: crate::agent_wake::WAKE_WINDOW_SECS,
            max_inflight: crate::agent_wake::MAX_INFLIGHT_WAKES,
            per_caller_max: crate::agent_wake::WAKE_PER_CALLER_MAX,
            stale_wake_secs: crate::agent_wake::WAKE_STALE_SECS,
        }
    }
}

/// `file_convert` spawn-timeout policy, exposed in the `[convert]` config
/// section (ANAI-286).
///
/// A conversion is a subprocess spawn. Before this section existed the spawn
/// was awaited unconditionally (`cmd.output().await`, unwrapped), so a launcher
/// that hung hung the calling turn with it — `shell_exec` has had a policy
/// timeout since forever; `file_convert` had none. Cheap to survive while every
/// recipe was pandoc or headless Chrome; not cheap once a recipe is a Python
/// extractor whose runtime scales with page count.
///
/// Split of responsibility, deliberate: the *value* belongs to the recipe (it
/// is a property of the conversion — `pdf -> md` on a 300-page document is
/// legitimately slower than `md -> pdf`), and the *policy* belongs to the
/// operator (this section). Neither is per-agent: a conversion does not get
/// slower because of who asked for it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ConvertConfig {
    /// Timeout applied to a recipe that declares no `timeout_secs` of its own.
    /// Default: 120.
    pub default_timeout_secs: u64,
    /// Ceiling on any recipe-declared `timeout_secs`. A recipe asking for more
    /// is clamped down to this and the clamp is disclosed in the log line
    /// (requested AND enforced), never silently honored. Default: 600.
    pub max_timeout_secs: u64,
}

impl Default for ConvertConfig {
    fn default() -> Self {
        Self {
            default_timeout_secs: 120,
            max_timeout_secs: 600,
        }
    }
}

impl ConvertConfig {
    /// Resolve the effective timeout for a recipe, given its declared value.
    ///
    /// Returns `(effective_secs, requested_secs_if_clamped)`. The second slot is
    /// `Some(requested)` only when the recipe asked for more than the operator's
    /// ceiling, so a caller can disclose both numbers — same clamp-and-disclose
    /// contract as the ANAI-201 async-reply deadline band.
    ///
    /// A declared `0` is treated as "not declared": zero would mean an instantly
    /// expiring conversion, which is never what an operator means, and the
    /// manifest loader rejects it anyway. Both bounds are floored at 1 so a
    /// misconfigured `0` in `[convert]` cannot make every conversion fail.
    pub fn resolve_timeout(&self, recipe_secs: Option<u64>) -> (u64, Option<u64>) {
        let ceiling = self.max_timeout_secs.max(1);
        match recipe_secs.filter(|s| *s > 0) {
            None => (self.default_timeout_secs.max(1).min(ceiling), None),
            Some(requested) if requested > ceiling => (ceiling, Some(requested)),
            Some(requested) => (requested, None),
        }
    }
}

/// Async-reply deadline bounds exposed in the `[async_reply]` config section
/// (ANAI-201). Governs the sender-supplied `timeout` on `agent_send_async`,
/// which is what turns the reply *debt* (ANAI-196) from an eventual guarantee
/// into a bounded one.
///
/// Runtime reads go through
/// `openfang_types::async_reply::{default_timeout_secs, min_timeout_secs,
/// max_timeout_secs, clamp_timeout_secs}`, which layer env-var overrides on top
/// of whatever the kernel installs from this section at boot.
///
/// These are knobs rather than constants on purpose: there is no empirical
/// distribution of woken-turn durations yet, so every value below is an
/// admitted guess. Each correlation records both the requested and the clamped
/// timeout, so the real distribution accumulates for free and these can be set
/// from data later.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AsyncReplyConfig {
    /// Deadline applied when the sender omits `timeout_secs`. Default: 900
    /// (15m). Not clamped into the min/max band — an operator who sets it
    /// outside their own band has expressed intent for the omitted case.
    pub default_timeout_secs: u64,
    /// Lower bound on a sender-supplied deadline. Default: 60. Stops an
    /// optimistic caller from shredding legitimate long turns fleet-wide.
    pub min_timeout_secs: u64,
    /// Upper bound on a sender-supplied deadline. Default: 3600 (1h). Caps how
    /// long one correlation may hold a per-caller in-flight slot, and stops a
    /// caller opting out of the guarantee with an absurd value.
    pub max_timeout_secs: u64,
}

impl Default for AsyncReplyConfig {
    fn default() -> Self {
        Self {
            default_timeout_secs: crate::async_reply::DEFAULT_TIMEOUT_SECS,
            min_timeout_secs: crate::async_reply::MIN_TIMEOUT_SECS,
            max_timeout_secs: crate::async_reply::MAX_TIMEOUT_SECS,
        }
    }
}

/// Agent-to-agent messaging switches exposed in the `[agent_messaging]` config
/// section (ANAI-307).
///
/// Runtime reads go through
/// `openfang_types::agent_messaging::sync_agent_send_enabled`, which the kernel
/// installs from this section at boot and again on config hot-reload.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentMessagingConfig {
    /// Whether the synchronous `agent_send` tool may run. Default: true.
    /// Setting it false makes `agent_send` refuse and point the caller at
    /// `agent_send_async`; the sync code path stays in place so the switch can
    /// be flipped back.
    pub sync_agent_send_enabled: bool,
}

impl Default for AgentMessagingConfig {
    fn default() -> Self {
        Self {
            sync_agent_send_enabled: true,
        }
    }
}

/// `[progress_updates]`: fleet-wide pacing for progress posts.
///
/// Applies to `channel_send` calls that leave out the recipient, which is the
/// form RULES.md tells agents to use for progress. Explicit-recipient sends
/// are deliberate deliveries and are never throttled.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ProgressUpdatesConfig {
    /// Minimum seconds between two progress posts by the same agent to the
    /// same channel. Default: 60. `0` turns the limit off.
    pub min_interval_secs: u64,
}

impl Default for ProgressUpdatesConfig {
    fn default() -> Self {
        Self {
            min_interval_secs: crate::progress_updates::DEFAULT_MIN_INTERVAL_SECS,
        }
    }
}

/// Heartbeat monitor settings exposed in `[heartbeat]` config section.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeartbeatSettings {
    /// Seconds of inactivity before a reactive agent is marked as unresponsive.
    /// Default: 180. Set higher to prevent idle hands from being marked as crashed.
    #[serde(default = "default_heartbeat_timeout")]
    pub default_timeout_secs: u64,
}

fn default_heartbeat_timeout() -> u64 {
    180
}

impl Default for HeartbeatSettings {
    fn default() -> Self {
        Self {
            default_timeout_secs: default_heartbeat_timeout(),
        }
    }
}

/// Dashboard authentication (username/password login).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AuthConfig {
    /// Enable username/password authentication for the dashboard.
    pub enabled: bool,
    /// Admin username.
    pub username: String,
    /// Argon2id password hash (PHC string format).
    /// Generate with: openfang auth hash-password
    pub password_hash: String,
    /// Session token lifetime in hours (default: 168 = 7 days).
    pub session_ttl_hours: u64,
}

impl Default for AuthConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            username: "admin".to_string(),
            password_hash: String::new(),
            session_ttl_hours: 168,
        }
    }
}

/// OAuth client ID overrides for PKCE flows.
///
/// Configure in config.toml:
/// ```toml
/// [oauth]
/// google_client_id = "your-google-client-id"
/// github_client_id = "your-github-client-id"
/// ```
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct OAuthConfig {
    /// Google OAuth2 client ID for PKCE flow.
    pub google_client_id: Option<String>,
    /// GitHub OAuth client ID for PKCE flow.
    pub github_client_id: Option<String>,
    /// Microsoft (Entra ID) OAuth client ID.
    pub microsoft_client_id: Option<String>,
    /// Slack OAuth client ID.
    pub slack_client_id: Option<String>,
}

/// Global spending budget configuration.
///
/// Set limits to 0.0 for unlimited. All limits apply across all agents.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BudgetConfig {
    /// Maximum total cost in USD per hour (0.0 = unlimited).
    pub max_hourly_usd: f64,
    /// Maximum total cost in USD per day (0.0 = unlimited).
    pub max_daily_usd: f64,
    /// Maximum total cost in USD per month (0.0 = unlimited).
    pub max_monthly_usd: f64,
    /// Alert threshold as a fraction (0.0 - 1.0). Trigger warnings at this % of any limit.
    pub alert_threshold: f64,
    /// Default per-agent hourly token limit override. When set (> 0), all agents
    /// will be overridden to this value. Set to 0 to keep each agent's own limit.
    /// Use this to globally raise or lower the token budget for all agents.
    pub default_max_llm_tokens_per_hour: u64,
}

impl Default for BudgetConfig {
    fn default() -> Self {
        Self {
            max_hourly_usd: 0.0,
            max_daily_usd: 0.0,
            max_monthly_usd: 0.0,
            alert_threshold: 0.8,
            default_max_llm_tokens_per_hour: 0,
        }
    }
}

fn default_max_cron_jobs() -> usize {
    500
}

/// Configuration entry for an MCP server.
///
/// This is the config.toml representation. The runtime `McpServerConfig`
/// struct is constructed from this during kernel boot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfigEntry {
    /// Display name for this server.
    pub name: String,
    /// Transport configuration.
    pub transport: McpTransportEntry,
    /// Request timeout in seconds.
    #[serde(default = "default_mcp_timeout")]
    pub timeout_secs: u64,
    /// Environment variables to pass through (e.g., ["GITHUB_PERSONAL_ACCESS_TOKEN"]).
    #[serde(default)]
    pub env: Vec<String>,
    /// Extra HTTP headers for SSE / Streamable-HTTP transports.
    /// Each entry is `"Header-Name: value"` (e.g., `"Authorization: Bearer <token>"`).
    #[serde(default)]
    pub headers: Vec<String>,
}

fn default_mcp_timeout() -> u64 {
    30
}

/// Transport configuration for an MCP server.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum McpTransportEntry {
    /// Subprocess with JSON-RPC over stdin/stdout.
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
    },
    /// HTTP Server-Sent Events.
    Sse { url: String },
    /// Streamable HTTP (MCP 2025-03-26+).
    Http { url: String },
}

/// A2A (Agent-to-Agent) protocol configuration.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct A2aConfig {
    /// Whether A2A is enabled.
    pub enabled: bool,
    /// Path to serve A2A endpoints (default: "/a2a").
    #[serde(default = "default_a2a_path")]
    pub listen_path: String,
    /// External A2A agents to connect to.
    #[serde(default)]
    pub external_agents: Vec<ExternalAgent>,
}

fn default_a2a_path() -> String {
    "/a2a".to_string()
}

/// An external A2A agent to discover and interact with.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalAgent {
    /// Display name.
    pub name: String,
    /// Agent endpoint URL.
    pub url: String,
}

fn default_language() -> String {
    "en".to_string()
}

fn default_true() -> bool {
    true
}

fn default_auto_thread() -> String {
    "false".to_string()
}

fn default_thread_ttl() -> u64 {
    24
}

/// `[operator_alerts]`: channel for problems only the host operator can fix.
/// `channel` is the adapter key (e.g. `"discord"`), `recipient` the
/// adapter's target id (a Discord channel id). Both empty = off.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct OperatorAlertsConfig {
    pub channel: String,
    pub recipient: String,
}

impl OperatorAlertsConfig {
    /// Some((channel, recipient)) only when both are set.
    pub fn target(&self) -> Option<(&str, &str)> {
        let (c, r) = (self.channel.trim(), self.recipient.trim());
        (!c.is_empty() && !r.is_empty()).then_some((c, r))
    }
}

impl Default for KernelConfig {
    fn default() -> Self {
        let home_dir = openfang_home_dir();
        Self {
            data_dir: home_dir.join("data"),
            home_dir,
            log_level: "info".to_string(),
            api_listen: "127.0.0.1:50051".to_string(),
            network_enabled: false,
            default_model: DefaultModelConfig::default(),
            model_override: None,
            memory: MemoryConfig::default(),
            network: NetworkConfig::default(),
            channels: ChannelsConfig::default(),
            api_key: String::new(),
            mode: KernelMode::default(),
            language: "en".to_string(),
            users: Vec::new(),
            mcp_servers: Vec::new(),
            a2a: None,
            usage_footer: UsageFooterMode::default(),
            web: WebConfig::default(),
            fallback_providers: Vec::new(),
            browser: BrowserConfig::default(),
            extensions: ExtensionsConfig::default(),
            vault: VaultConfig::default(),
            workspaces_dir: None,
            media: crate::media::MediaConfig::default(),
            links: crate::media::LinkConfig::default(),
            reload: ReloadConfig::default(),
            webhook_triggers: None,
            approval: crate::approval::ApprovalPolicy::default(),
            gatekeeper: crate::gatekeeper::GatekeeperConfig::default(),
            operator_alerts: OperatorAlertsConfig::default(),
            max_cron_jobs: default_max_cron_jobs(),
            include: Vec::new(),
            exec_policy: ExecPolicy::default(),
            file_policy: FilePolicy::default(),
            bindings: Vec::new(),
            broadcast: BroadcastConfig::default(),
            auto_reply: AutoReplyConfig::default(),
            canvas: CanvasConfig::default(),
            tts: TtsConfig::default(),
            docker: DockerSandboxConfig::default(),
            pairing: PairingConfig::default(),
            auth_profiles: HashMap::new(),
            thinking: None,
            budget: BudgetConfig::default(),
            provider_urls: HashMap::new(),
            provider_api_keys: HashMap::new(),
            oauth: OAuthConfig::default(),
            auth: AuthConfig::default(),
            workflows_dir: None,
            heartbeat: HeartbeatSettings::default(),
            watchdog: WatchdogConfig::default(),
            agent_wake: AgentWakeConfig::default(),
            async_reply: AsyncReplyConfig::default(),
            agent_messaging: AgentMessagingConfig::default(),
            progress_updates: ProgressUpdatesConfig::default(),
            convert: ConvertConfig::default(),
            skills: HashMap::new(),
            turn_context: TurnContextConfig::default(),
            context: ContextConfig::default(),
            fact_staleness: FactStalenessConfig::default(),
            recall: RecallConfig::default(),
        }
    }
}

impl KernelConfig {
    /// Resolved workspaces root directory.
    pub fn effective_workspaces_dir(&self) -> PathBuf {
        self.workspaces_dir
            .clone()
            .unwrap_or_else(|| self.home_dir.join("workspaces"))
    }

    /// Resolve the API key env var name for a provider.
    ///
    /// Checks: 1) explicit `provider_api_keys` mapping, 2) `auth_profiles` first entry,
    /// 3) convention `{PROVIDER_UPPER}_API_KEY`.
    pub fn resolve_api_key_env(&self, provider: &str) -> String {
        // 1. Explicit mapping in [provider_api_keys]
        if let Some(env_var) = self.provider_api_keys.get(provider) {
            return env_var.clone();
        }
        // 2. Auth profiles (first profile by priority)
        if let Some(profiles) = self.auth_profiles.get(provider) {
            let mut sorted: Vec<_> = profiles.iter().collect();
            sorted.sort_by_key(|p| p.priority);
            if let Some(best) = sorted.first() {
                return best.api_key_env.clone();
            }
        }
        // 3. Convention: NVIDIA → NVIDIA_API_KEY
        format!("{}_API_KEY", provider.to_uppercase().replace('-', "_"))
    }

    // ----- ANAI-280: resolved config sections -----
    //
    // Four knob blocks accreted at the root of `config.toml` one ticket at a
    // time (`[recall]` 233, `[fact_staleness]` 259, `[context]` 260,
    // `[turn_context]` 128), each taking a root table because that was the
    // cheapest thing to write. They now have canonical nested homes under
    // `[memory]` and `[context]`.
    //
    // The root spellings stay readable rather than being renamed outright,
    // because `KernelConfig` has no `deny_unknown_fields`: a hard rename would
    // make every config file still carrying the old spelling revert silently
    // to the compiled defaults, with a clean boot and no log line. That is
    // exactly the failure mode this pair of accessors exists to prevent —
    // `summary_weight` snapping 1.05 → 1.25 and the operator's fidelity fix
    // un-shipping in silence.
    //
    // `#[serde(alias)]` cannot cover this: an alias renames a field within its
    // parent, it cannot map a nested table onto a root one.

    /// Kind-aware recall ranking, nested spelling preferred.
    ///
    /// `[memory.recall]` wins when present; otherwise the deprecated root
    /// `[recall]` is used.
    pub fn recall_config(&self) -> RecallConfig {
        self.memory.recall.unwrap_or(self.recall)
    }

    /// Fact staleness ladder, nested spelling preferred.
    ///
    /// `[memory.fact_staleness]` wins when present; otherwise the deprecated
    /// root `[fact_staleness]` is used.
    pub fn fact_staleness_config(&self) -> FactStalenessConfig {
        self.memory.fact_staleness.unwrap_or(self.fact_staleness)
    }

    /// Per-turn context envelope, nested spelling preferred.
    ///
    /// `[context.turn_context]` wins when present; otherwise the deprecated
    /// root `[turn_context]` is used.
    pub fn turn_context_config(&self) -> TurnContextConfig {
        self.context.turn_context.unwrap_or(self.turn_context)
    }

    /// Root-table spellings this config still relies on, as
    /// `(old_address, new_address)` pairs, for the boot-time deprecation
    /// warning.
    ///
    /// A root section counts as "relied on" only when the nested spelling is
    /// absent **and** the root values differ from the compiled defaults. An
    /// operator who never wrote the section at all gets no warning; one who
    /// wrote it with exactly the default values gets none either, which is
    /// harmless — there is nothing to lose when the shim is deleted.
    pub fn deprecated_config_sections(&self) -> Vec<(&'static str, &'static str)> {
        let mut out = Vec::new();
        if self.memory.recall.is_none() && self.recall != RecallConfig::default() {
            out.push(("[recall]", "[memory.recall]"));
        }
        if self.memory.fact_staleness.is_none()
            && self.fact_staleness != FactStalenessConfig::default()
        {
            out.push(("[fact_staleness]", "[memory.fact_staleness]"));
        }
        if self.context.turn_context.is_none() && self.turn_context != TurnContextConfig::default()
        {
            out.push(("[turn_context]", "[context.turn_context]"));
        }
        out
    }
}

/// SECURITY: Custom Debug impl redacts sensitive fields (api_key).
impl std::fmt::Debug for KernelConfig {
    // operator_alerts omitted: routing info only, nothing to debug-print.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KernelConfig")
            .field("home_dir", &self.home_dir)
            .field("data_dir", &self.data_dir)
            .field("log_level", &self.log_level)
            .field("api_listen", &self.api_listen)
            .field("network_enabled", &self.network_enabled)
            .field("default_model", &self.default_model)
            .field("memory", &self.memory)
            .field("network", &self.network)
            .field("channels", &self.channels)
            .field(
                "api_key",
                &if self.api_key.is_empty() {
                    "<empty>"
                } else {
                    "<redacted>"
                },
            )
            .field("mode", &self.mode)
            .field("language", &self.language)
            .field("users", &format!("{} user(s)", self.users.len()))
            .field(
                "mcp_servers",
                &format!("{} server(s)", self.mcp_servers.len()),
            )
            .field("a2a", &self.a2a.as_ref().map(|a| a.enabled))
            .field("usage_footer", &self.usage_footer)
            .field("web", &self.web)
            .field(
                "fallback_providers",
                &format!("{} provider(s)", self.fallback_providers.len()),
            )
            .field("browser", &self.browser)
            .field("extensions", &self.extensions)
            .field("vault", &format!("enabled={}", self.vault.enabled))
            .field("workspaces_dir", &self.workspaces_dir)
            .field(
                "media",
                &format!(
                    "image={} audio={} video={}",
                    self.media.image_description,
                    self.media.audio_transcription,
                    self.media.video_description
                ),
            )
            .field("links", &format!("enabled={}", self.links.enabled))
            .field("reload", &self.reload.mode)
            .field(
                "webhook_triggers",
                &self.webhook_triggers.as_ref().map(|w| w.enabled),
            )
            .field(
                "approval",
                &format!("{} tool(s)", self.approval.require_approval.len()),
            )
            .field("max_cron_jobs", &self.max_cron_jobs)
            .field("include", &format!("{} file(s)", self.include.len()))
            .field("exec_policy", &self.exec_policy.mode)
            .field("file_policy", &self.file_policy.enabled)
            .field("bindings", &format!("{} binding(s)", self.bindings.len()))
            .field(
                "broadcast",
                &format!("{} route(s)", self.broadcast.routes.len()),
            )
            .field(
                "auto_reply",
                &format!("enabled={}", self.auto_reply.enabled),
            )
            .field("canvas", &format!("enabled={}", self.canvas.enabled))
            .field("tts", &format!("enabled={}", self.tts.enabled))
            .field("docker", &format!("enabled={}", self.docker.enabled))
            .field("pairing", &format!("enabled={}", self.pairing.enabled))
            .field(
                "auth_profiles",
                &format!("{} provider(s)", self.auth_profiles.len()),
            )
            .field("thinking", &self.thinking.is_some())
            .field(
                "provider_api_keys",
                &format!("{} mapping(s)", self.provider_api_keys.len()),
            )
            .field("auth", &format!("enabled={}", self.auth.enabled))
            .field(
                "watchdog",
                &format!(
                    "llm={}s mcp={}s idle={}s",
                    self.watchdog.llm_call_timeout_secs,
                    self.watchdog.mcp_tool_timeout_secs,
                    self.watchdog.stream_idle_timeout_secs
                ),
            )
            .field(
                "agent_wake",
                &format!(
                    "emit={} tree={} window={}s inflight={} per_caller={} stale={}s",
                    self.agent_wake.emit_max,
                    self.agent_wake.tree_budget_max,
                    self.agent_wake.window_secs,
                    self.agent_wake.max_inflight,
                    self.agent_wake.per_caller_max,
                    self.agent_wake.stale_wake_secs
                ),
            )
            .field(
                "async_reply",
                &format!(
                    "default={}s min={}s max={}s",
                    self.async_reply.default_timeout_secs,
                    self.async_reply.min_timeout_secs,
                    self.async_reply.max_timeout_secs
                ),
            )
            .field(
                "agent_messaging",
                &format!(
                    "sync_agent_send={}",
                    if self.agent_messaging.sync_agent_send_enabled {
                        "on"
                    } else {
                        "OFF"
                    }
                ),
            )
            .field("skills", &format!("{} skill config(s)", self.skills.len()))
            .finish()
    }
}

/// Resolve the OpenFang home directory.
///
/// Priority: `OPENFANG_HOME` env var > `~/.openfang`.
fn openfang_home_dir() -> PathBuf {
    if let Ok(home) = std::env::var("OPENFANG_HOME") {
        return PathBuf::from(home);
    }
    dirs::home_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(".openfang")
}

/// Default LLM model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DefaultModelConfig {
    /// Provider name (e.g., "anthropic", "openai").
    pub provider: String,
    /// Model identifier.
    pub model: String,
    /// Environment variable name for the API key.
    pub api_key_env: String,
    /// Optional base URL override.
    pub base_url: Option<String>,
    /// Per-message subprocess turn timeout in seconds for the default model.
    ///
    /// Forwarded to `DriverConfig.subprocess_timeout_secs` when the primary
    /// driver is constructed. Currently honored only by
    /// `provider = "claude-code"`; other providers accept the field for
    /// forward-compatibility but ignore it today. The
    /// `OPENFANG_SUBPROCESS_TIMEOUT_SECS` env var, if set, wins over this
    /// field at driver-construction time.
    pub subprocess_timeout_secs: Option<u64>,
}

impl Default for DefaultModelConfig {
    fn default() -> Self {
        Self {
            provider: "anthropic".to_string(),
            model: "claude-sonnet-4-20250514".to_string(),
            api_key_env: "ANTHROPIC_API_KEY".to_string(),
            base_url: None,
            subprocess_timeout_secs: None,
        }
    }
}

/// Memory substrate configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryConfig {
    /// Path to SQLite database file.
    pub sqlite_path: Option<PathBuf>,
    /// Embedding model for semantic search.
    pub embedding_model: String,
    /// Maximum memories before consolidation is triggered.
    pub consolidation_threshold: u64,
    /// Memory decay rate (0.0 = no decay, 1.0 = aggressive decay).
    pub decay_rate: f32,
    /// Embedding provider (e.g., "openai", "ollama"). None = auto-detect.
    #[serde(default)]
    pub embedding_provider: Option<String>,
    /// Environment variable name for the embedding API key.
    #[serde(default)]
    pub embedding_api_key_env: Option<String>,
    /// How often to run memory consolidation (hours). 0 = disabled.
    #[serde(default = "default_consolidation_interval")]
    pub consolidation_interval_hours: u64,
    /// `[memory.consolidation]` — the **model-backed** episode-summary pass
    /// (ANAI-226). Ships disabled; see [`ConsolidationConfig::enabled`].
    ///
    /// Not to be confused with [`MemoryConfig::consolidation_interval_hours`]
    /// directly above, which paces the deterministic decay + MEMORY.md sweep
    /// and makes no model calls. Two different jobs that history gave similar
    /// names: that one is a *cadence*, this one is a *model call*.
    #[serde(default)]
    pub consolidation: ConsolidationConfig,
    /// Whether the deterministic MEMORY.md managed-block sweep runs (ANAI-168).
    /// On by default; it makes no model calls and only rewrites the fenced
    /// region of each agent's MEMORY.md. Set false to disable entirely.
    #[serde(default = "default_memory_md_sweep")]
    pub memory_md_sweep: bool,
    /// Memory backend: "sqlite" (default) or "http".
    #[serde(default = "default_memory_backend")]
    pub backend: String,
    /// HTTP memory API URL (when backend = "http").
    /// e.g., "http://127.0.0.1:5500"
    #[serde(default)]
    pub http_url: Option<String>,
    /// Env var name holding the HTTP memory API bearer token.
    #[serde(default)]
    pub http_token_env: Option<String>,
    /// Idle gap (minutes) after which the next captured turn starts a NEW
    /// episode instead of resuming the open one (ADR 0001 §2.2).
    ///
    /// **Default 0 — close-on-timer is disabled fleet-wide.** Zero or negative
    /// means episodes only ever close explicitly, and the idle sweep task does
    /// not spawn at all (ANAI-219). Arming it is a deliberate, one-way act:
    /// the first sweep after boot closes every episode already past the gap.
    /// 120 is the value to reach for when you do arm it — long enough that a
    /// lunch break does not shred one work session into three, short enough
    /// that yesterday's context is not stapled onto this morning's.
    ///
    /// `[memory]` is restart-required (`config_reload`), and the sweep task
    /// spawns at boot: editing this does nothing until the daemon bounces.
    #[serde(default = "default_episode_idle_timeout")]
    pub episode_idle_timeout_minutes: i64,

    /// `[memory.recall]` — the canonical home of kind-aware recall ranking
    /// (ANAI-280). `None` means the section was not written here; the
    /// deprecated root `[recall]` is then used. See
    /// [`KernelConfig::recall_config`].
    #[serde(default)]
    pub recall: Option<RecallConfig>,

    /// `[memory.fact_staleness]` — the canonical home of the tier-3 fact
    /// staleness ladder (ANAI-280). `None` means the section was not written
    /// here; the deprecated root `[fact_staleness]` is then used. See
    /// [`KernelConfig::fact_staleness_config`].
    ///
    /// Nested under `[memory]` rather than `[context]` because staleness is a
    /// property of a stored claim row, not of the window it is injected into.
    #[serde(default)]
    pub fact_staleness: Option<FactStalenessConfig>,
}

/// Episodes end when they end, not on a clock.
///
/// Zero disables close-on-timer: the only close path is an explicit
/// `memory_episode_close`. See `openfang_memory::episode::
/// DEFAULT_IDLE_TIMEOUT_MINUTES` for why silence is not evidence that a work
/// session ended. Set a positive number of minutes to arm the timer.
fn default_episode_idle_timeout() -> i64 {
    0
}

fn default_consolidation_interval() -> u64 {
    24
}

fn default_memory_md_sweep() -> bool {
    true
}

fn default_memory_backend() -> String {
    "sqlite".to_string()
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            sqlite_path: None,
            embedding_model: "all-MiniLM-L6-v2".to_string(),
            consolidation_threshold: 10_000,
            decay_rate: 0.1,
            embedding_provider: None,
            embedding_api_key_env: None,
            consolidation_interval_hours: default_consolidation_interval(),
            consolidation: ConsolidationConfig::default(),
            memory_md_sweep: default_memory_md_sweep(),
            backend: default_memory_backend(),
            http_url: None,
            http_token_env: None,
            episode_idle_timeout_minutes: default_episode_idle_timeout(),
            recall: None,
            fact_staleness: None,
        }
    }
}

/// `[memory.consolidation]` in `config.toml`: the second daemon-owned model
/// call (ANAI-226), after the approval gatekeeper.
///
/// Shape deliberately mirrors
/// [`crate::gatekeeper::GatekeeperConfig`] so the daemon has **one** idiom for
/// "a model call with no agent turn in flight" rather than two dialects — same
/// `enabled` / `provider` / `model` / `timeout_secs` / `failure_threshold`
/// vocabulary, fed to the same `BackgroundLlmRequest`.
///
/// # What the daemon does with this
///
/// When an episode closes (ANAI-219's idle sweep, or an explicit
/// `memory_episode_close`), the close is committed **first** with a null
/// summary; the summary is synthesized afterwards, out of transaction. A
/// provider outage therefore costs a summary, never a close.
///
/// `[memory.consolidation]` carries no interval key on purpose: summarisation
/// happens *on close*, so the idle sweep's cadence already is consolidation's
/// cadence. A second timer here would be a second answer to a question that
/// already has one.
///
/// **Changes require a daemon restart.** `[memory]` as a whole is on
/// `config_reload`'s restart-required list, and the sweep task that drives
/// this is spawned at boot.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ConsolidationConfig {
    /// Master switch. Ships **off**.
    ///
    /// Off, episode lifecycle still works end to end — episodes open, close on
    /// the idle timer, and simply carry a null summary. Deterministic memory
    /// behaviour is free; a recurring unattended model call that spends real
    /// tokens on a fleet the operator did not opt in for is not, and is not a
    /// thing anyone should inherit from a version bump.
    pub enabled: bool,
    /// Provider for the summariser. Empty = the daemon's default provider.
    pub provider: String,
    /// Pinned summariser model, as a **canonical catalog id, never an alias**.
    ///
    /// `"haiku"` resolves through the alias table to whatever the newest Haiku
    /// happens to be, which lets a catalog bump silently change what writes
    /// into memory. Never the closing agent's own model either: an agent must
    /// not choose the model that summarises it, and the fallback chain quietly
    /// becoming the summariser is a regression no test would catch.
    ///
    /// Haiku-class by default because this is a bounded compression of text the
    /// daemon already holds — the cheap tier is the right tier, and it will run
    /// on every close forever.
    pub model: String,
    /// Wall-clock budget for one summary call.
    ///
    /// Expiry means the episode keeps its null summary and the daemon moves
    /// on — the opposite of the gatekeeper's fail-closed escalation, and the
    /// reason `background_complete` reports rather than decides.
    pub timeout_secs: u64,
    /// Output ceiling for one summary. A summary that needs an essay is not a
    /// summary, and a small ceiling bounds the blast radius of a prompt-injected
    /// episode talking the summariser into writing at length.
    pub max_tokens: u32,
    /// Consecutive failures before this purpose's circuit breaker opens.
    ///
    /// The breaker is **per-purpose**: tripping consolidation must not disarm
    /// the approval judge, and vice versa. It does not self-recover — recovery
    /// is the call site's, as a probe on a later tick.
    pub failure_threshold: u32,
    /// Maximum episodes summarised in a single sweep tick. Concurrency is 1.
    ///
    /// Serialised on purpose: the sweep is on a timer, so there is no latency
    /// argument for parallelism, and N concurrent unattended calls turn a
    /// provider hiccup into a thundering herd against one breaker.
    ///
    /// **8 is a deliberately conservative starting number, not a measured
    /// one.** Whatever the cap defers must be logged, never silently dropped:
    /// a silent cap reads as "we did them all".
    pub max_per_tick: u32,
    /// Minimum stored rows an episode must carry before it earns a summary.
    ///
    /// **This is a corpus-quality floor, not a cost control.** Measured on the
    /// live fleet: of 268 timer closes, 149 were 1–2 turns, and 55% of the
    /// entire summary corpus was derived from five turns or fewer — ~725-char
    /// paragraphs compressing a single exchange. Those rows then get boosted by
    /// `recall.summary_weight` and hand up to `summary_slot_ratio` of every
    /// recall's slots, displacing the verbatim turn the exchange actually
    /// produced. The idle timer manufactures them: a wall clock cannot know
    /// whether a topic ended, so an agent that answers one question and goes
    /// quiet gets an "episode".
    ///
    /// The episode still **closes**; it just does not earn a recall slot. Set
    /// `0` to disable the floor entirely and restore pre-ANAI-272 behaviour —
    /// [`openfang_memory::episode::MIN_MATERIAL_ROWS`] remains the hard floor
    /// beneath it either way, since one row is not material to summarise.
    ///
    /// Counted on **stored rows**, never `turn_count`: rows are what actually
    /// feed the model, they exclude soft-deletes, and a turn that stored
    /// nothing is a turn with nothing to summarise.
    pub min_rows_to_summarize: u32,
}

impl Default for ConsolidationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: String::new(),
            model: "claude-haiku-4-5-20251001".to_string(),
            timeout_secs: 30,
            max_tokens: 512,
            failure_threshold: 3,
            max_per_tick: 8,
            min_rows_to_summarize: 3,
        }
    }
}

#[cfg(test)]
mod consolidation_config_tests {
    use super::*;

    /// ANAI-226: the shipped defaults are the inert ones, and the summariser is
    /// pinned to a canonical catalog id rather than an alias — `"haiku"` would
    /// resolve through the alias table to whatever the newest Haiku happens to
    /// be, silently changing what writes into memory on a catalog bump.
    #[test]
    fn defaults_are_inert_and_the_summariser_is_pinned_by_id() {
        let cfg = ConsolidationConfig::default();
        assert!(!cfg.enabled, "the model pass must ship off");
        assert!(cfg.provider.is_empty(), "empty = daemon default provider");
        assert_eq!(cfg.max_per_tick, 8);
        assert!(
            !cfg.model.is_empty(),
            "an empty model id reaches the driver verbatim; there is no fallback"
        );
        assert!(
            cfg.model.contains('-') && cfg.model != "haiku",
            "the summariser must be pinned to a canonical id, never an alias"
        );
    }

    /// The block is optional: a `config.toml` written before ANAI-226 must keep
    /// parsing, and must come back inert rather than half-populated.
    #[test]
    fn absent_block_defaults_to_inert() {
        let mem: MemoryConfig = toml::from_str("consolidation_interval_hours = 24").unwrap();
        assert!(!mem.consolidation.enabled);
        assert_eq!(mem.consolidation.max_per_tick, 8);
    }

    /// ANAI-272: the thin-episode floor ships **on**, unlike the rest of the
    /// consolidation block. It spends nothing and only declines to write — the
    /// inert-by-default argument covers unattended model calls, and this is the
    /// absence of one.
    #[test]
    fn the_thin_episode_floor_ships_armed_and_is_disablable() {
        assert_eq!(ConsolidationConfig::default().min_rows_to_summarize, 3);
        let mem: MemoryConfig =
            toml::from_str("[consolidation]\nmin_rows_to_summarize = 0\n").unwrap();
        assert_eq!(mem.consolidation.min_rows_to_summarize, 0);
    }

    /// `[memory.consolidation]` is a nested table under `[memory]`, so it has to
    /// coexist with the flat `consolidation_*` keys that already live there —
    /// including `consolidation_interval_hours`, which paces a different job
    /// entirely and must not be shadowed by the table's name.
    #[test]
    fn nested_table_coexists_with_the_flat_consolidation_keys() {
        let toml_src = "\
consolidation_interval_hours = 12
consolidation_threshold = 500

[consolidation]
enabled = true
model = \"claude-haiku-4-5-20251001\"
max_per_tick = 3
";
        let mem: MemoryConfig = toml::from_str(toml_src).unwrap();
        assert_eq!(mem.consolidation_interval_hours, 12);
        assert_eq!(mem.consolidation_threshold, 500);
        assert!(mem.consolidation.enabled);
        assert_eq!(mem.consolidation.max_per_tick, 3);
        // Unset keys inside the table still come from the defaults.
        assert_eq!(mem.consolidation.failure_threshold, 3);
        assert_eq!(mem.consolidation.timeout_secs, 30);
    }

    /// `config_reload` diffs `[memory]` by its serialized form and puts any
    /// change on the restart-required list. The nested block must therefore
    /// round-trip through serde, or an operator edit would be invisible.
    #[test]
    fn nested_block_round_trips_for_the_reload_diff() {
        let mut mem = MemoryConfig::default();
        mem.consolidation.enabled = true;
        let before = serde_json::to_string(&MemoryConfig::default()).unwrap();
        let after = serde_json::to_string(&mem).unwrap();
        assert_ne!(
            before, after,
            "a consolidation edit must be visible to the reload diff"
        );
    }
}

/// Network layer configuration.
#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NetworkConfig {
    /// libp2p listen addresses.
    pub listen_addresses: Vec<String>,
    /// Bootstrap peers for DHT.
    pub bootstrap_peers: Vec<String>,
    /// Enable mDNS for local discovery.
    pub mdns_enabled: bool,
    /// Maximum number of connected peers.
    pub max_peers: u32,
    /// Pre-shared secret for OFP HMAC authentication (required when network is enabled).
    pub shared_secret: String,
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            listen_addresses: vec!["/ip4/0.0.0.0/tcp/0".to_string()],
            bootstrap_peers: vec![],
            mdns_enabled: true,
            max_peers: 50,
            shared_secret: String::new(),
        }
    }
}

/// SECURITY: Custom Debug impl redacts sensitive fields (shared_secret).
impl std::fmt::Debug for NetworkConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NetworkConfig")
            .field("listen_addresses", &self.listen_addresses)
            .field("bootstrap_peers", &self.bootstrap_peers)
            .field("mdns_enabled", &self.mdns_enabled)
            .field("max_peers", &self.max_peers)
            .field(
                "shared_secret",
                &if self.shared_secret.is_empty() {
                    "<empty>"
                } else {
                    "<redacted>"
                },
            )
            .finish()
    }
}

/// Channel bridge configuration.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ChannelsConfig {
    /// Telegram bot configuration (None = disabled).
    pub telegram: Option<TelegramConfig>,
    /// Discord bot configuration (None = disabled).
    pub discord: Option<DiscordConfig>,
    /// Slack bot configuration (None = disabled).
    pub slack: Option<SlackConfig>,
    /// WhatsApp Cloud API configuration (None = disabled).
    pub whatsapp: Option<WhatsAppConfig>,
    /// Signal (via signal-cli) configuration (None = disabled).
    pub signal: Option<SignalConfig>,
    /// Matrix protocol configuration (None = disabled).
    pub matrix: Option<MatrixConfig>,
    /// Email (IMAP/SMTP) configuration (None = disabled).
    pub email: Option<EmailConfig>,
    /// Microsoft Teams configuration (None = disabled).
    pub teams: Option<TeamsConfig>,
    /// Mattermost configuration (None = disabled).
    pub mattermost: Option<MattermostConfig>,
    /// IRC configuration (None = disabled).
    pub irc: Option<IrcConfig>,
    /// Google Chat configuration (None = disabled).
    pub google_chat: Option<GoogleChatConfig>,
    /// Twitch chat configuration (None = disabled).
    pub twitch: Option<TwitchConfig>,
    /// Rocket.Chat configuration (None = disabled).
    pub rocketchat: Option<RocketChatConfig>,
    /// Zulip configuration (None = disabled).
    pub zulip: Option<ZulipConfig>,
    /// XMPP/Jabber configuration (None = disabled).
    pub xmpp: Option<XmppConfig>,
    // Wave 3 — High-value channels
    /// LINE Messaging API configuration (None = disabled).
    pub line: Option<LineConfig>,
    /// Viber Bot API configuration (None = disabled).
    pub viber: Option<ViberConfig>,
    /// Facebook Messenger configuration (None = disabled).
    pub messenger: Option<MessengerConfig>,
    /// Reddit API configuration (None = disabled).
    pub reddit: Option<RedditConfig>,
    /// Mastodon Streaming API configuration (None = disabled).
    pub mastodon: Option<MastodonConfig>,
    /// Bluesky/AT Protocol configuration (None = disabled).
    pub bluesky: Option<BlueskyConfig>,
    /// Feishu/Lark Open Platform configuration (None = disabled).
    pub feishu: Option<FeishuConfig>,
    /// Revolt (Discord-like) configuration (None = disabled).
    pub revolt: Option<RevoltConfig>,
    // Wave 4 — Enterprise & community channels
    /// Nextcloud Talk configuration (None = disabled).
    pub nextcloud: Option<NextcloudConfig>,
    /// Guilded bot configuration (None = disabled).
    pub guilded: Option<GuildedConfig>,
    /// Keybase chat configuration (None = disabled).
    pub keybase: Option<KeybaseConfig>,
    /// Threema Gateway configuration (None = disabled).
    pub threema: Option<ThreemaConfig>,
    /// Nostr relay configuration (None = disabled).
    pub nostr: Option<NostrConfig>,
    /// Webex bot configuration (None = disabled).
    pub webex: Option<WebexConfig>,
    /// Pumble bot configuration (None = disabled).
    pub pumble: Option<PumbleConfig>,
    /// Flock bot configuration (None = disabled).
    pub flock: Option<FlockConfig>,
    /// Twist API configuration (None = disabled).
    pub twist: Option<TwistConfig>,
    // Wave 5 — Niche & differentiating channels
    /// Mumble text chat configuration (None = disabled).
    pub mumble: Option<MumbleConfig>,
    /// DingTalk robot configuration — webhook mode (None = disabled).
    pub dingtalk: Option<DingTalkConfig>,
    /// DingTalk Stream mode — long-lived WebSocket (None = disabled).
    pub dingtalk_stream: Option<DingTalkStreamConfig>,
    /// Discourse forum configuration (None = disabled).
    pub discourse: Option<DiscourseConfig>,
    /// Gitter streaming configuration (None = disabled).
    pub gitter: Option<GitterConfig>,
    /// ntfy.sh pub/sub configuration (None = disabled).
    pub ntfy: Option<NtfyConfig>,
    /// Gotify notification configuration (None = disabled).
    pub gotify: Option<GotifyConfig>,
    /// Generic webhook configuration (None = disabled).
    pub webhook: Option<WebhookConfig>,
    /// LinkedIn messaging configuration (None = disabled).
    pub linkedin: Option<LinkedInConfig>,
    /// WeCom/WeChat Work configuration (None = disabled).
    pub wecom: Option<WeComConfig>,
    /// MQTT pub/sub configuration (None = disabled).
    pub mqtt: Option<MqttConfig>,
}

/// Telegram channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TelegramConfig {
    /// Env var name holding the bot token (NOT the token itself).
    pub bot_token_env: String,
    /// Telegram user IDs allowed to interact (empty = allow all).
    /// Accepts strings for consistency; numeric TOML integers are coerced to strings.
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_users: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Polling interval in seconds.
    pub poll_interval_secs: u64,
    /// Custom Telegram Bot API base URL for proxies or mirrors.
    /// Defaults to `https://api.telegram.org` when not set.
    #[serde(default)]
    pub api_url: Option<String>,
    /// Default chat ID for outgoing messages when no recipient is specified.
    /// Allows channel_send(channel="telegram", message="...") without a recipient.
    #[serde(default)]
    pub default_chat_id: Option<String>,
    /// Forum topic routing: maps `message_thread_id` to an agent name.
    /// When a message arrives inside a Telegram forum topic whose thread id is
    /// listed here, the bridge dispatches it to the named agent instead of the
    /// default. Threads not listed fall back to `default_agent`.
    /// Issue #780.
    #[serde(default)]
    pub thread_routes: HashMap<i64, String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for TelegramConfig {
    fn default() -> Self {
        Self {
            bot_token_env: "TELEGRAM_BOT_TOKEN".to_string(),
            allowed_users: vec![],
            default_agent: None,
            poll_interval_secs: 1,
            api_url: None,
            default_chat_id: None,
            thread_routes: HashMap::new(),
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Discord channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DiscordConfig {
    /// Env var name holding the bot token (NOT the token itself).
    pub bot_token_env: String,
    /// Guild (server) IDs allowed to interact (empty = allow all).
    /// Accepts strings for consistency with other channel configs.
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_guilds: Vec<String>,
    /// User IDs allowed to interact (empty = allow all).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_users: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Gateway intents bitmask (default: 37377 = GUILDS | GUILD_MESSAGES | DIRECT_MESSAGES | MESSAGE_CONTENT).
    /// GUILDS is required for GUILD_CREATE / CHANNEL_* events, which populate the
    /// (guild_id, channel_name) → channel_id cache used by ANAI-55 recipient resolution.
    pub intents: u64,
    /// Ignore messages from other bots (default: true).
    /// Set to false to allow bot-to-bot interactions in multi-agent setups.
    #[serde(default = "default_true")]
    pub ignore_bots: bool,
    /// Default channel ID for outgoing messages when no recipient is specified.
    #[serde(default)]
    pub default_channel_id: Option<String>,
    /// Channel IDs that respond without requiring @mention (free response mode).
    /// In these channels, the bot responds to all group messages without needing to be mentioned.
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub free_response_channels: Vec<String>,
    /// Auto-thread behavior: "true" (always create thread), "false" (never), "smart" (only when @mentioned).
    /// Default: "false"
    #[serde(default = "default_auto_thread")]
    pub auto_thread: String,
    /// Per-attachment ceiling, in bytes, for materializing inbound file
    /// attachments to local disk (ANAI-137). Default 25 MiB — Discord's own
    /// non-Nitro upload limit, so under normal operation it cannot be hit.
    ///
    /// Files larger than this are surfaced to the agent as a URL-only
    /// descriptor (pre-ANAI-137 behaviour) instead of being downloaded.
    /// `0` disables inbound materialization entirely. Values above the
    /// adapter's hard 25 MiB fetch ceiling are clamped with a warning.
    #[serde(default = "default_max_upload_bytes")]
    pub max_upload_bytes: u64,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

/// Default inbound attachment materialization cap: 25 MiB (Discord's
/// non-Nitro upload limit).
fn default_max_upload_bytes() -> u64 {
    25 * 1024 * 1024
}

impl Default for DiscordConfig {
    fn default() -> Self {
        Self {
            bot_token_env: "DISCORD_BOT_TOKEN".to_string(),
            allowed_guilds: vec![],
            allowed_users: vec![],
            default_agent: None,
            intents: 37377,
            ignore_bots: true,
            default_channel_id: None,
            free_response_channels: vec![],
            auto_thread: "false".to_string(),
            max_upload_bytes: default_max_upload_bytes(),
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Slack channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SlackConfig {
    /// Env var name holding the app-level token (xapp-) for Socket Mode.
    pub app_token_env: String,
    /// Env var name holding the bot token (xoxb-) for REST API.
    pub bot_token_env: String,
    /// Channel IDs allowed to interact (empty = allow all).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_channels: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
    /// Automatically reply to follow-up messages in threads where bot was mentioned.
    #[serde(default = "default_true")]
    pub auto_thread_reply: bool,
    /// Hours to track a thread after last interaction (default: 24).
    #[serde(default = "default_thread_ttl")]
    pub thread_ttl_hours: u64,
    /// Whether to unfurl (expand previews for) links in messages (default: true).
    #[serde(default = "default_true")]
    pub unfurl_links: bool,
}

impl Default for SlackConfig {
    fn default() -> Self {
        Self {
            app_token_env: "SLACK_APP_TOKEN".to_string(),
            bot_token_env: "SLACK_BOT_TOKEN".to_string(),
            allowed_channels: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
            auto_thread_reply: true,
            thread_ttl_hours: 24,
            unfurl_links: true,
        }
    }
}

/// WhatsApp Cloud API channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WhatsAppConfig {
    /// Env var name holding the access token (Cloud API mode).
    pub access_token_env: String,
    /// Env var name holding the webhook verify token (Cloud API mode).
    pub verify_token_env: String,
    /// WhatsApp Business phone number ID (Cloud API mode).
    pub phone_number_id: String,
    /// Port to listen for webhook callbacks (Cloud API mode).
    pub webhook_port: u16,
    /// Env var name holding the WhatsApp Web gateway URL (QR/Web mode).
    /// When set, outgoing messages are routed through the gateway instead of Cloud API.
    pub gateway_url_env: String,
    /// Allowed phone numbers (empty = allow all).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_users: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for WhatsAppConfig {
    fn default() -> Self {
        Self {
            access_token_env: "WHATSAPP_ACCESS_TOKEN".to_string(),
            verify_token_env: "WHATSAPP_VERIFY_TOKEN".to_string(),
            phone_number_id: String::new(),
            webhook_port: 8443,
            gateway_url_env: "WHATSAPP_WEB_GATEWAY_URL".to_string(),
            allowed_users: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Signal channel adapter configuration (via signal-cli REST API).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SignalConfig {
    /// URL of the signal-cli REST API (e.g., "http://localhost:8080").
    pub api_url: String,
    /// Registered phone number.
    pub phone_number: String,
    /// Allowed phone numbers (empty = allow all).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_users: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for SignalConfig {
    fn default() -> Self {
        Self {
            api_url: "http://localhost:8080".to_string(),
            phone_number: String::new(),
            allowed_users: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Matrix protocol channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MatrixConfig {
    /// Matrix homeserver URL (e.g., `"https://matrix.org"`).
    pub homeserver_url: String,
    /// Bot user ID (e.g., "@openfang:matrix.org").
    pub user_id: String,
    /// Env var name holding the access token.
    pub access_token_env: String,
    /// Env var name holding the MSC2918 refresh token (optional).
    ///
    /// When set, the adapter auto-recovers from `M_UNKNOWN_TOKEN` 401 responses
    /// by calling `POST /_matrix/client/v3/refresh`. Required for matrix.org
    /// since the 2025-04-07 migration to MAS (Matrix Authentication Service).
    #[serde(default)]
    pub refresh_token_env: Option<String>,
    /// Room IDs to listen in (empty = all joined rooms).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_rooms: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Whether to auto-accept room invites (default: false).
    #[serde(default)]
    pub auto_accept_invites: bool,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for MatrixConfig {
    fn default() -> Self {
        Self {
            homeserver_url: "https://matrix.org".to_string(),
            user_id: String::new(),
            access_token_env: "MATRIX_ACCESS_TOKEN".to_string(),
            refresh_token_env: None,
            allowed_rooms: vec![],
            default_agent: None,
            auto_accept_invites: false,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Email (IMAP/SMTP) channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EmailConfig {
    /// IMAP server host.
    pub imap_host: String,
    /// IMAP port (993 for TLS).
    pub imap_port: u16,
    /// SMTP server host.
    pub smtp_host: String,
    /// SMTP port (587 for STARTTLS).
    pub smtp_port: u16,
    /// Email address (used for both IMAP and SMTP).
    pub username: String,
    /// Env var name holding the password.
    pub password_env: String,
    /// Poll interval in seconds.
    pub poll_interval_secs: u64,
    /// IMAP folders to monitor.
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub folders: Vec<String>,
    /// Only process emails from these senders (empty = all).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_senders: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for EmailConfig {
    fn default() -> Self {
        Self {
            imap_host: String::new(),
            imap_port: 993,
            smtp_host: String::new(),
            smtp_port: 587,
            username: String::new(),
            password_env: "EMAIL_PASSWORD".to_string(),
            poll_interval_secs: 30,
            folders: vec!["INBOX".to_string()],
            allowed_senders: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Microsoft Teams (Bot Framework v3) channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TeamsConfig {
    /// Azure Bot App ID.
    pub app_id: String,
    /// Env var name holding the app password.
    pub app_password_env: String,
    /// Port for the incoming webhook.
    pub webhook_port: u16,
    /// Allowed tenant IDs (empty = allow all).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_tenants: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for TeamsConfig {
    fn default() -> Self {
        Self {
            app_id: String::new(),
            app_password_env: "TEAMS_APP_PASSWORD".to_string(),
            webhook_port: 3978,
            allowed_tenants: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Mattermost channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MattermostConfig {
    /// Mattermost server URL (e.g., `"https://mattermost.example.com"`).
    pub server_url: String,
    /// Env var name holding the bot token.
    pub token_env: String,
    /// Allowed channel IDs (empty = all).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_channels: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for MattermostConfig {
    fn default() -> Self {
        Self {
            server_url: String::new(),
            token_env: "MATTERMOST_TOKEN".to_string(),
            allowed_channels: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// IRC channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct IrcConfig {
    /// IRC server hostname.
    pub server: String,
    /// IRC server port.
    pub port: u16,
    /// Bot nickname.
    pub nick: String,
    /// Env var name holding the server password (optional).
    pub password_env: Option<String>,
    /// Channels to join (e.g., `["#openfang", "#general"]`).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub channels: Vec<String>,
    /// Use TLS (requires tokio-native-tls).
    pub use_tls: bool,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for IrcConfig {
    fn default() -> Self {
        Self {
            server: "irc.libera.chat".to_string(),
            port: 6667,
            nick: "openfang".to_string(),
            password_env: None,
            channels: vec![],
            use_tls: false,
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Google Chat channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GoogleChatConfig {
    /// Env var name holding the service account JSON key.
    pub service_account_env: String,
    /// Space IDs to listen in.
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub space_ids: Vec<String>,
    /// Port for the incoming webhook.
    pub webhook_port: u16,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for GoogleChatConfig {
    fn default() -> Self {
        Self {
            service_account_env: "GOOGLE_CHAT_SERVICE_ACCOUNT".to_string(),
            space_ids: vec![],
            webhook_port: 8444,
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Twitch chat channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TwitchConfig {
    /// Env var name holding the OAuth token.
    pub oauth_token_env: String,
    /// Twitch channels to join (without #).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub channels: Vec<String>,
    /// Bot nickname.
    pub nick: String,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for TwitchConfig {
    fn default() -> Self {
        Self {
            oauth_token_env: "TWITCH_OAUTH_TOKEN".to_string(),
            channels: vec![],
            nick: "openfang".to_string(),
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Rocket.Chat channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RocketChatConfig {
    /// Rocket.Chat server URL.
    pub server_url: String,
    /// Env var name holding the auth token.
    pub token_env: String,
    /// User ID for the bot.
    pub user_id: String,
    /// Allowed channel IDs (empty = all).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_channels: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for RocketChatConfig {
    fn default() -> Self {
        Self {
            server_url: String::new(),
            token_env: "ROCKETCHAT_TOKEN".to_string(),
            user_id: String::new(),
            allowed_channels: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Zulip channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ZulipConfig {
    /// Zulip server URL.
    pub server_url: String,
    /// Bot email address.
    pub bot_email: String,
    /// Env var name holding the API key.
    pub api_key_env: String,
    /// Streams to listen in.
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub streams: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for ZulipConfig {
    fn default() -> Self {
        Self {
            server_url: String::new(),
            bot_email: String::new(),
            api_key_env: "ZULIP_API_KEY".to_string(),
            streams: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// XMPP/Jabber channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct XmppConfig {
    /// JID (e.g., "bot@jabber.org").
    pub jid: String,
    /// Env var name holding the password.
    pub password_env: String,
    /// XMPP server hostname (defaults to JID domain).
    pub server: String,
    /// XMPP server port.
    pub port: u16,
    /// MUC rooms to join.
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub rooms: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for XmppConfig {
    fn default() -> Self {
        Self {
            jid: String::new(),
            password_env: "XMPP_PASSWORD".to_string(),
            server: String::new(),
            port: 5222,
            rooms: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

// ── Wave 3 channel configs ─────────────────────────────────────────

/// LINE Messaging API channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LineConfig {
    /// Env var name holding the channel secret.
    pub channel_secret_env: String,
    /// Env var name holding the channel access token.
    pub access_token_env: String,
    /// Port for the incoming webhook.
    pub webhook_port: u16,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for LineConfig {
    fn default() -> Self {
        Self {
            channel_secret_env: "LINE_CHANNEL_SECRET".to_string(),
            access_token_env: "LINE_CHANNEL_ACCESS_TOKEN".to_string(),
            webhook_port: 8450,
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Viber Bot API channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ViberConfig {
    /// Env var name holding the auth token.
    pub auth_token_env: String,
    /// Webhook URL for receiving messages.
    pub webhook_url: String,
    /// Port for the incoming webhook.
    pub webhook_port: u16,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for ViberConfig {
    fn default() -> Self {
        Self {
            auth_token_env: "VIBER_AUTH_TOKEN".to_string(),
            webhook_url: String::new(),
            webhook_port: 8451,
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Facebook Messenger Platform channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MessengerConfig {
    /// Env var name holding the page access token.
    pub page_token_env: String,
    /// Env var name holding the webhook verify token.
    pub verify_token_env: String,
    /// Port for the incoming webhook.
    pub webhook_port: u16,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for MessengerConfig {
    fn default() -> Self {
        Self {
            page_token_env: "MESSENGER_PAGE_TOKEN".to_string(),
            verify_token_env: "MESSENGER_VERIFY_TOKEN".to_string(),
            webhook_port: 8452,
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Reddit API channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RedditConfig {
    /// Reddit app client ID.
    pub client_id: String,
    /// Env var name holding the client secret.
    pub client_secret_env: String,
    /// Reddit bot username.
    pub username: String,
    /// Env var name holding the bot password.
    pub password_env: String,
    /// Subreddits to monitor.
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub subreddits: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for RedditConfig {
    fn default() -> Self {
        Self {
            client_id: String::new(),
            client_secret_env: "REDDIT_CLIENT_SECRET".to_string(),
            username: String::new(),
            password_env: "REDDIT_PASSWORD".to_string(),
            subreddits: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Mastodon Streaming API channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MastodonConfig {
    /// Mastodon instance URL (e.g., `"https://mastodon.social"`).
    pub instance_url: String,
    /// Env var name holding the access token.
    pub access_token_env: String,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for MastodonConfig {
    fn default() -> Self {
        Self {
            instance_url: String::new(),
            access_token_env: "MASTODON_ACCESS_TOKEN".to_string(),
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Bluesky/AT Protocol channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BlueskyConfig {
    /// Bluesky identifier (handle or DID).
    pub identifier: String,
    /// Env var name holding the app password.
    pub app_password_env: String,
    /// PDS service URL.
    pub service_url: String,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for BlueskyConfig {
    fn default() -> Self {
        Self {
            identifier: String::new(),
            app_password_env: "BLUESKY_APP_PASSWORD".to_string(),
            service_url: "https://bsky.social".to_string(),
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Feishu inbound event receive mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum FeishuMode {
    /// Receive events via HTTP webhook callback.
    Webhook,
    /// Receive events via WebSocket long connection.
    #[default]
    Websocket,
}

/// Feishu/Lark Open Platform channel adapter configuration.
///
/// Supports both Feishu (China domestic, `open.feishu.cn`) and Lark
/// (International, `open.larksuite.com`) via the `region` field.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FeishuConfig {
    /// Feishu app ID.
    pub app_id: String,
    /// Env var name holding the app secret.
    pub app_secret_env: String,
    /// Inbound receive mode (`webhook` or `websocket`).
    pub mode: FeishuMode,
    /// Port for the incoming webhook.
    pub webhook_port: u16,
    /// Region: "cn" for Feishu (open.feishu.cn), "intl" for Lark (open.larksuite.com).
    pub region: String,
    /// Webhook URL path (default: "/feishu/webhook").
    pub webhook_path: String,
    /// Optional verification token for webhook event validation.
    pub verification_token: Option<String>,
    /// Env var name holding the encrypt key for event decryption (AES-256-CBC).
    pub encrypt_key_env: Option<String>,
    /// Bot name aliases for group-chat @mention detection.
    #[serde(default)]
    pub bot_names: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for FeishuConfig {
    fn default() -> Self {
        Self {
            app_id: String::new(),
            app_secret_env: "FEISHU_APP_SECRET".to_string(),
            mode: FeishuMode::Websocket,
            webhook_port: 8453,
            region: "cn".to_string(),
            webhook_path: "/feishu/webhook".to_string(),
            verification_token: None,
            encrypt_key_env: None,
            bot_names: Vec::new(),
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// WeCom/WeChat Work channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WeComConfig {
    /// WeCom corp ID.
    pub corp_id: String,
    /// WeCom application agent ID.
    pub agent_id: String,
    /// Env var name holding the application secret.
    pub secret_env: String,
    /// Port for the incoming webhook.
    pub webhook_port: u16,
    /// Callback verification token (optional, for URL verification).
    pub token: Option<String>,
    /// Encoding AES key for callback (optional, for encrypted mode).
    pub encoding_aes_key: Option<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for WeComConfig {
    fn default() -> Self {
        Self {
            corp_id: String::new(),
            agent_id: String::new(),
            secret_env: "WECOM_SECRET".to_string(),
            webhook_port: 8454,
            token: None,
            encoding_aes_key: None,
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// MQTT channel adapter configuration.
///
/// Provides a generic MQTT pub/sub interface for IoT and messaging integration.
/// Supports standard MQTT 3.1.1/5.0 brokers with optional TLS and authentication.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MqttConfig {
    /// MQTT broker URL (e.g., `"tcp://broker.hivemq.com:1883"` or `"ssl://broker.example.com:8883"`).
    pub broker_url: String,
    /// Client identifier (empty = auto-generated).
    pub client_id: String,
    /// Topic to subscribe to for incoming messages.
    pub subscribe_topic: String,
    /// Topic to publish responses to (empty = same as subscribe_topic).
    pub publish_topic: String,
    /// Env var name holding the username (optional).
    pub username_env: String,
    /// Env var name holding the password (optional).
    pub password_env: String,
    /// Use TLS/SSL connection.
    pub use_tls: bool,
    /// Keep-alive interval in seconds.
    pub keep_alive_secs: u16,
    /// Clean session flag.
    pub clean_session: bool,
    /// QoS level for subscriptions (0, 1, or 2).
    pub qos: u8,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for MqttConfig {
    fn default() -> Self {
        Self {
            broker_url: "tcp://broker.hivemq.com:1883".to_string(),
            client_id: String::new(),
            subscribe_topic: "openfang/inbox".to_string(),
            publish_topic: String::new(),
            username_env: "MQTT_USERNAME".to_string(),
            password_env: "MQTT_PASSWORD".to_string(),
            use_tls: false,
            keep_alive_secs: 60,
            clean_session: true,
            qos: 1,
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Revolt (Discord-like) channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RevoltConfig {
    /// Env var name holding the bot token.
    pub bot_token_env: String,
    /// Revolt API URL (set to your self-hosted instance URL if not using revolt.chat).
    pub api_url: String,
    /// Revolt WebSocket URL (set to your self-hosted instance WS URL if not using revolt.chat).
    pub ws_url: String,
    /// Restrict to specific channel IDs (empty = all channels the bot is in).
    #[serde(default)]
    pub allowed_channels: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for RevoltConfig {
    fn default() -> Self {
        Self {
            bot_token_env: "REVOLT_BOT_TOKEN".to_string(),
            api_url: "https://api.revolt.chat".to_string(),
            ws_url: "wss://ws.revolt.chat".to_string(),
            allowed_channels: Vec::new(),
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

// ── Wave 4 channel configs ─────────────────────────────────────────

/// Nextcloud Talk channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NextcloudConfig {
    /// Nextcloud server URL.
    pub server_url: String,
    /// Env var name holding the auth token.
    pub token_env: String,
    /// Room tokens to listen in (empty = all).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_rooms: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for NextcloudConfig {
    fn default() -> Self {
        Self {
            server_url: String::new(),
            token_env: "NEXTCLOUD_TOKEN".to_string(),
            allowed_rooms: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Guilded bot channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GuildedConfig {
    /// Env var name holding the bot token.
    pub bot_token_env: String,
    /// Server IDs to listen in (empty = all).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub server_ids: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for GuildedConfig {
    fn default() -> Self {
        Self {
            bot_token_env: "GUILDED_BOT_TOKEN".to_string(),
            server_ids: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Keybase chat channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KeybaseConfig {
    /// Keybase username.
    pub username: String,
    /// Env var name holding the paper key.
    pub paperkey_env: String,
    /// Team names to listen in (empty = all DMs).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_teams: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for KeybaseConfig {
    fn default() -> Self {
        Self {
            username: String::new(),
            paperkey_env: "KEYBASE_PAPERKEY".to_string(),
            allowed_teams: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Threema Gateway channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ThreemaConfig {
    /// Threema Gateway ID.
    pub threema_id: String,
    /// Env var name holding the API secret.
    pub secret_env: String,
    /// Port for the incoming webhook.
    pub webhook_port: u16,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for ThreemaConfig {
    fn default() -> Self {
        Self {
            threema_id: String::new(),
            secret_env: "THREEMA_SECRET".to_string(),
            webhook_port: 8454,
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Nostr relay channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NostrConfig {
    /// Env var name holding the private key (nsec or hex).
    pub private_key_env: String,
    /// Relay URLs to connect to.
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub relays: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for NostrConfig {
    fn default() -> Self {
        Self {
            private_key_env: "NOSTR_PRIVATE_KEY".to_string(),
            relays: vec!["wss://relay.damus.io".to_string()],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Webex bot channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WebexConfig {
    /// Env var name holding the bot token.
    pub bot_token_env: String,
    /// Room IDs to listen in (empty = all).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_rooms: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for WebexConfig {
    fn default() -> Self {
        Self {
            bot_token_env: "WEBEX_BOT_TOKEN".to_string(),
            allowed_rooms: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Pumble bot channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PumbleConfig {
    /// Env var name holding the bot token.
    pub bot_token_env: String,
    /// Port for the incoming webhook.
    pub webhook_port: u16,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for PumbleConfig {
    fn default() -> Self {
        Self {
            bot_token_env: "PUMBLE_BOT_TOKEN".to_string(),
            webhook_port: 8455,
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Flock bot channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FlockConfig {
    /// Env var name holding the bot token.
    pub bot_token_env: String,
    /// Port for the incoming webhook.
    pub webhook_port: u16,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for FlockConfig {
    fn default() -> Self {
        Self {
            bot_token_env: "FLOCK_BOT_TOKEN".to_string(),
            webhook_port: 8456,
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Twist API v3 channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TwistConfig {
    /// Env var name holding the API token.
    pub token_env: String,
    /// Workspace ID.
    pub workspace_id: String,
    /// Channel IDs to listen in (empty = all).
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub allowed_channels: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for TwistConfig {
    fn default() -> Self {
        Self {
            token_env: "TWIST_TOKEN".to_string(),
            workspace_id: String::new(),
            allowed_channels: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

// ── Wave 5 channel configs ─────────────────────────────────────────

/// Mumble text chat channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MumbleConfig {
    /// Mumble server hostname.
    pub host: String,
    /// Mumble server port.
    pub port: u16,
    /// Bot username.
    pub username: String,
    /// Env var name holding the server password.
    pub password_env: String,
    /// Channel to join.
    pub channel: String,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for MumbleConfig {
    fn default() -> Self {
        Self {
            host: String::new(),
            port: 64738,
            username: "openfang".to_string(),
            password_env: "MUMBLE_PASSWORD".to_string(),
            channel: String::new(),
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// DingTalk Robot API channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DingTalkConfig {
    /// Env var name holding the webhook access token.
    pub access_token_env: String,
    /// Env var name holding the signing secret.
    pub secret_env: String,
    /// Port for the incoming webhook.
    pub webhook_port: u16,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for DingTalkConfig {
    fn default() -> Self {
        Self {
            access_token_env: "DINGTALK_ACCESS_TOKEN".to_string(),
            secret_env: "DINGTALK_SECRET".to_string(),
            webhook_port: 8457,
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// DingTalk Stream channel adapter configuration.
///
/// Uses the DingTalk Stream Mode (WebSocket long-connection) instead of
/// the legacy webhook approach. Requires an Enterprise Internal App with
/// Stream Mode enabled in the DingTalk Open Platform console.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DingTalkStreamConfig {
    /// Env var holding the App Key (client_id).
    pub app_key_env: String,
    /// Env var holding the App Secret (client_secret).
    pub app_secret_env: String,
    /// Robot code for outbound batchSend (often same as app_key).
    pub robot_code_env: String,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for DingTalkStreamConfig {
    fn default() -> Self {
        Self {
            app_key_env: "DINGTALK_APP_KEY".to_string(),
            app_secret_env: "DINGTALK_APP_SECRET".to_string(),
            robot_code_env: "DINGTALK_ROBOT_CODE".to_string(),
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Discourse forum channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DiscourseConfig {
    /// Discourse base URL.
    pub base_url: String,
    /// Env var name holding the API key.
    pub api_key_env: String,
    /// API username.
    pub api_username: String,
    /// Category slugs to monitor.
    #[serde(default, deserialize_with = "deserialize_string_or_int_vec")]
    pub categories: Vec<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for DiscourseConfig {
    fn default() -> Self {
        Self {
            base_url: String::new(),
            api_key_env: "DISCOURSE_API_KEY".to_string(),
            api_username: "system".to_string(),
            categories: vec![],
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Gitter Streaming API channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GitterConfig {
    /// Env var name holding the auth token.
    pub token_env: String,
    /// Room ID to listen in.
    pub room_id: String,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for GitterConfig {
    fn default() -> Self {
        Self {
            token_env: "GITTER_TOKEN".to_string(),
            room_id: String::new(),
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// ntfy.sh pub/sub channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NtfyConfig {
    /// ntfy server URL.
    pub server_url: String,
    /// Topic to subscribe/publish to.
    pub topic: String,
    /// Env var name holding the auth token (optional for public topics).
    pub token_env: String,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for NtfyConfig {
    fn default() -> Self {
        Self {
            server_url: "https://ntfy.sh".to_string(),
            topic: String::new(),
            token_env: "NTFY_TOKEN".to_string(),
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Gotify WebSocket channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GotifyConfig {
    /// Gotify server URL.
    pub server_url: String,
    /// Env var name holding the app token (for sending).
    pub app_token_env: String,
    /// Env var name holding the client token (for receiving).
    pub client_token_env: String,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for GotifyConfig {
    fn default() -> Self {
        Self {
            server_url: String::new(),
            app_token_env: "GOTIFY_APP_TOKEN".to_string(),
            client_token_env: "GOTIFY_CLIENT_TOKEN".to_string(),
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// Generic webhook channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WebhookConfig {
    /// Env var name holding the HMAC signing secret.
    pub secret_env: String,
    /// Port to listen for incoming webhooks.
    pub listen_port: u16,
    /// URL to POST outgoing messages to.
    pub callback_url: Option<String>,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for WebhookConfig {
    fn default() -> Self {
        Self {
            secret_env: "WEBHOOK_SECRET".to_string(),
            listen_port: 8460,
            callback_url: None,
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

/// LinkedIn Messaging API channel adapter configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LinkedInConfig {
    /// Env var name holding the OAuth2 access token.
    pub access_token_env: String,
    /// Organization ID for messaging.
    pub organization_id: String,
    /// Default agent name to route messages to.
    pub default_agent: Option<String>,
    /// Per-channel behavior overrides.
    #[serde(default)]
    pub overrides: ChannelOverrides,
}

impl Default for LinkedInConfig {
    fn default() -> Self {
        Self {
            access_token_env: "LINKEDIN_ACCESS_TOKEN".to_string(),
            organization_id: String::new(),
            default_agent: None,
            overrides: ChannelOverrides::default(),
        }
    }
}

impl KernelConfig {
    /// Validate the configuration, returning a list of warnings.
    ///
    /// Checks that env vars referenced by configured channels are set.
    pub fn validate(&self) -> Vec<String> {
        let mut warnings = Vec::new();

        if let Some(ref tg) = self.channels.telegram {
            if std::env::var(&tg.bot_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Telegram configured but {} is not set",
                    tg.bot_token_env
                ));
            }
        }
        if let Some(ref dc) = self.channels.discord {
            if std::env::var(&dc.bot_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Discord configured but {} is not set",
                    dc.bot_token_env
                ));
            }
        }
        if let Some(ref sl) = self.channels.slack {
            if std::env::var(&sl.app_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Slack configured but {} is not set",
                    sl.app_token_env
                ));
            }
            if std::env::var(&sl.bot_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Slack configured but {} is not set",
                    sl.bot_token_env
                ));
            }
        }
        if let Some(ref wa) = self.channels.whatsapp {
            if std::env::var(&wa.access_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "WhatsApp configured but {} is not set",
                    wa.access_token_env
                ));
            }
        }
        if let Some(ref mx) = self.channels.matrix {
            if std::env::var(&mx.access_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Matrix configured but {} is not set",
                    mx.access_token_env
                ));
            }
        }
        if let Some(ref em) = self.channels.email {
            if std::env::var(&em.password_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Email configured but {} is not set",
                    em.password_env
                ));
            }
        }
        if let Some(ref t) = self.channels.teams {
            if std::env::var(&t.app_password_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Teams configured but {} is not set",
                    t.app_password_env
                ));
            }
        }
        if let Some(ref m) = self.channels.mattermost {
            if std::env::var(&m.token_env).unwrap_or_default().is_empty() {
                warnings.push(format!(
                    "Mattermost configured but {} is not set",
                    m.token_env
                ));
            }
        }
        if let Some(ref z) = self.channels.zulip {
            if std::env::var(&z.api_key_env).unwrap_or_default().is_empty() {
                warnings.push(format!("Zulip configured but {} is not set", z.api_key_env));
            }
        }
        if let Some(ref tw) = self.channels.twitch {
            if std::env::var(&tw.oauth_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Twitch configured but {} is not set",
                    tw.oauth_token_env
                ));
            }
        }
        if let Some(ref rc) = self.channels.rocketchat {
            if std::env::var(&rc.token_env).unwrap_or_default().is_empty() {
                warnings.push(format!(
                    "Rocket.Chat configured but {} is not set",
                    rc.token_env
                ));
            }
        }
        if let Some(ref gc) = self.channels.google_chat {
            if std::env::var(&gc.service_account_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Google Chat configured but {} is not set",
                    gc.service_account_env
                ));
            }
        }
        if let Some(ref x) = self.channels.xmpp {
            if std::env::var(&x.password_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!("XMPP configured but {} is not set", x.password_env));
            }
        }
        // Wave 3 channels
        if let Some(ref ln) = self.channels.line {
            if std::env::var(&ln.access_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "LINE configured but {} is not set",
                    ln.access_token_env
                ));
            }
        }
        if let Some(ref vb) = self.channels.viber {
            if std::env::var(&vb.auth_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Viber configured but {} is not set",
                    vb.auth_token_env
                ));
            }
        }
        if let Some(ref ms) = self.channels.messenger {
            if std::env::var(&ms.page_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Messenger configured but {} is not set",
                    ms.page_token_env
                ));
            }
        }
        if let Some(ref rd) = self.channels.reddit {
            if std::env::var(&rd.client_secret_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Reddit configured but {} is not set",
                    rd.client_secret_env
                ));
            }
        }
        if let Some(ref md) = self.channels.mastodon {
            if std::env::var(&md.access_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Mastodon configured but {} is not set",
                    md.access_token_env
                ));
            }
        }
        if let Some(ref bs) = self.channels.bluesky {
            if std::env::var(&bs.app_password_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Bluesky configured but {} is not set",
                    bs.app_password_env
                ));
            }
        }
        if let Some(ref fs) = self.channels.feishu {
            if std::env::var(&fs.app_secret_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Feishu configured but {} is not set",
                    fs.app_secret_env
                ));
            }
        }
        if let Some(ref rv) = self.channels.revolt {
            if std::env::var(&rv.bot_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Revolt configured but {} is not set",
                    rv.bot_token_env
                ));
            }
        }
        // Wave 4 channels
        if let Some(ref nc) = self.channels.nextcloud {
            if std::env::var(&nc.token_env).unwrap_or_default().is_empty() {
                warnings.push(format!(
                    "Nextcloud configured but {} is not set",
                    nc.token_env
                ));
            }
        }
        if let Some(ref gd) = self.channels.guilded {
            if std::env::var(&gd.bot_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Guilded configured but {} is not set",
                    gd.bot_token_env
                ));
            }
        }
        if let Some(ref kb) = self.channels.keybase {
            if std::env::var(&kb.paperkey_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Keybase configured but {} is not set",
                    kb.paperkey_env
                ));
            }
        }
        if let Some(ref tm) = self.channels.threema {
            if std::env::var(&tm.secret_env).unwrap_or_default().is_empty() {
                warnings.push(format!(
                    "Threema configured but {} is not set",
                    tm.secret_env
                ));
            }
        }
        if let Some(ref ns) = self.channels.nostr {
            if std::env::var(&ns.private_key_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Nostr configured but {} is not set",
                    ns.private_key_env
                ));
            }
        }
        if let Some(ref wx) = self.channels.webex {
            if std::env::var(&wx.bot_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Webex configured but {} is not set",
                    wx.bot_token_env
                ));
            }
        }
        if let Some(ref pb) = self.channels.pumble {
            if std::env::var(&pb.bot_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Pumble configured but {} is not set",
                    pb.bot_token_env
                ));
            }
        }
        if let Some(ref fl) = self.channels.flock {
            if std::env::var(&fl.bot_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Flock configured but {} is not set",
                    fl.bot_token_env
                ));
            }
        }
        if let Some(ref tw) = self.channels.twist {
            if std::env::var(&tw.token_env).unwrap_or_default().is_empty() {
                warnings.push(format!("Twist configured but {} is not set", tw.token_env));
            }
        }
        // Wave 5 channels
        if let Some(ref mb) = self.channels.mumble {
            if std::env::var(&mb.password_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Mumble configured but {} is not set",
                    mb.password_env
                ));
            }
        }
        if let Some(ref dt) = self.channels.dingtalk {
            if std::env::var(&dt.access_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "DingTalk configured but {} is not set",
                    dt.access_token_env
                ));
            }
        }
        if let Some(ref ds) = self.channels.dingtalk_stream {
            if std::env::var(&ds.app_key_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "DingTalk Stream configured but {} is not set",
                    ds.app_key_env
                ));
            }
            if std::env::var(&ds.app_secret_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "DingTalk Stream configured but {} is not set",
                    ds.app_secret_env
                ));
            }
        }
        if let Some(ref dc) = self.channels.discourse {
            if std::env::var(&dc.api_key_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Discourse configured but {} is not set",
                    dc.api_key_env
                ));
            }
        }
        if let Some(ref gt) = self.channels.gitter {
            if std::env::var(&gt.token_env).unwrap_or_default().is_empty() {
                warnings.push(format!("Gitter configured but {} is not set", gt.token_env));
            }
        }
        if let Some(ref nf) = self.channels.ntfy {
            if !nf.token_env.is_empty()
                && std::env::var(&nf.token_env).unwrap_or_default().is_empty()
            {
                warnings.push(format!("ntfy configured but {} is not set", nf.token_env));
            }
        }
        if let Some(ref gf) = self.channels.gotify {
            if std::env::var(&gf.app_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "Gotify configured but {} is not set",
                    gf.app_token_env
                ));
            }
        }
        if let Some(ref wh) = self.channels.webhook {
            if std::env::var(&wh.secret_env).unwrap_or_default().is_empty() {
                warnings.push(format!(
                    "Webhook configured but {} is not set",
                    wh.secret_env
                ));
            }
        }
        if let Some(ref li) = self.channels.linkedin {
            if std::env::var(&li.access_token_env)
                .unwrap_or_default()
                .is_empty()
            {
                warnings.push(format!(
                    "LinkedIn configured but {} is not set",
                    li.access_token_env
                ));
            }
        }

        // Web search provider validation
        match self.web.search_provider {
            SearchProvider::Brave => {
                if std::env::var(&self.web.brave.api_key_env)
                    .unwrap_or_default()
                    .is_empty()
                {
                    warnings.push(format!(
                        "Brave search selected but {} is not set",
                        self.web.brave.api_key_env
                    ));
                }
            }
            SearchProvider::Tavily => {
                if std::env::var(&self.web.tavily.api_key_env)
                    .unwrap_or_default()
                    .is_empty()
                {
                    warnings.push(format!(
                        "Tavily search selected but {} is not set",
                        self.web.tavily.api_key_env
                    ));
                }
            }
            SearchProvider::Perplexity => {
                if std::env::var(&self.web.perplexity.api_key_env)
                    .unwrap_or_default()
                    .is_empty()
                {
                    warnings.push(format!(
                        "Perplexity search selected but {} is not set",
                        self.web.perplexity.api_key_env
                    ));
                }
            }
            SearchProvider::Searxng => {
                if self.web.searxng.url.is_empty() {
                    warnings.push(
                        "Searxng search selected but searxng.url is not configured".to_string(),
                    );
                }
            }
            SearchProvider::DuckDuckGo | SearchProvider::Auto => {}
        }

        // --- Binding validation (channel_id) ---
        // Use the shared allowlist (CHANNELS_WITH_PLATFORM_ID_AS_CHANNEL) so this
        // validation cannot drift from the routing-time accessor in
        // ChannelMessage::channel_id(). Adapters not on the list may still
        // populate ctx.channel_id via metadata["channel_id"], but we cannot
        // detect that statically — so we warn conservatively and document the
        // metadata escape hatch in docs/channel-adapters.md.
        for (idx, binding) in self.bindings.iter().enumerate() {
            let rule = &binding.match_rule;
            if let Some(ref cid) = rule.channel_id {
                match rule.channel.as_deref() {
                    None => {
                        warnings.push(format!(
                            "Binding #{} (agent='{}') sets channel_id='{}' without channel; \
                             channel IDs are not portable across platforms. Pair with channel = \"discord\" (or similar).",
                            idx, binding.agent, cid
                        ));
                    }
                    Some(ch) => {
                        let ch_lower = ch.to_lowercase();
                        if !CHANNELS_WITH_PLATFORM_ID_AS_CHANNEL
                            .iter()
                            .any(|p| *p == ch_lower)
                        {
                            warnings.push(format!(
                                "Binding #{} (agent='{}') sets channel_id='{}' for channel='{}', \
                                 but the {} adapter does not populate ctx.channel_id from sender.platform_id; \
                                 this binding will only match if the adapter writes channel_id into message metadata.",
                                idx, binding.agent, cid, ch, ch
                            ));
                        }
                    }
                }
            }
        }

        // --- Production bounds validation ---
        // Clamp dangerous zero/extreme values to safe defaults instead of crashing.
        warnings
    }

    /// Clamp configuration values to safe production bounds.
    ///
    /// Called after loading config to prevent zero timeouts, unbounded buffers,
    /// or other misconfigurations that cause silent failures at runtime.
    pub fn clamp_bounds(&mut self) {
        // Browser timeout: min 5s, max 300s
        if self.browser.timeout_secs == 0 {
            self.browser.timeout_secs = 30;
        } else if self.browser.timeout_secs > 300 {
            self.browser.timeout_secs = 300;
        }

        // Browser max sessions: min 1, max 100
        if self.browser.max_sessions == 0 {
            self.browser.max_sessions = 3;
        } else if self.browser.max_sessions > 100 {
            self.browser.max_sessions = 100;
        }

        // Web fetch max_response_bytes: min 1KB, max 50MB
        if self.web.fetch.max_response_bytes == 0 {
            self.web.fetch.max_response_bytes = 5_000_000;
        } else if self.web.fetch.max_response_bytes > 50_000_000 {
            self.web.fetch.max_response_bytes = 50_000_000;
        }

        // Browser content cap: min 1K chars, max 1M chars. Zero would return an
        // empty page for every read; 1M chars is already ~250K tokens and would
        // blow any agent's context window.
        self.browser.max_content_chars = self.browser.max_content_chars.clamp(1_000, 1_000_000);

        // Web fetch timeout: min 5s, max 120s
        if self.web.fetch.timeout_secs == 0 {
            self.web.fetch.timeout_secs = 30;
        } else if self.web.fetch.timeout_secs > 120 {
            self.web.fetch.timeout_secs = 120;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = KernelConfig::default();
        assert_eq!(config.log_level, "info");
        assert_eq!(config.api_listen, "127.0.0.1:50051");
        assert!(!config.network_enabled);
    }

    #[test]
    fn test_config_serialization() {
        let config = KernelConfig::default();
        let toml_str = toml::to_string_pretty(&config).unwrap();
        assert!(toml_str.contains("log_level"));
    }

    #[test]
    fn test_binding_match_rule_deny_unknown_fields_rejects_typo() {
        // Typo (`channnel_id` with three n's) should fail to parse rather than
        // silently producing a no-op rule that matches every message.
        let toml_input = r#"
            channel = "discord"
            channnel_id = "12345"
        "#;
        let result: Result<BindingMatchRule, _> = toml::from_str(toml_input);
        assert!(
            result.is_err(),
            "expected deny_unknown_fields to reject typo'd field, got: {:?}",
            result
        );
    }

    #[test]
    fn test_surface_route_prefers_channel_id() {
        // ANAI-125: channel + channel_id → a room-post route. channel_id wins
        // over peer_id (the room is the more specific surface).
        let rule = BindingMatchRule {
            channel: Some("discord".to_string()),
            channel_id: Some("1515100439031451789".to_string()),
            peer_id: Some("1086446153098342510".to_string()),
            ..Default::default()
        };
        assert_eq!(
            rule.surface_route().as_deref(),
            Some("discord:1515100439031451789")
        );
    }

    #[test]
    fn test_surface_route_falls_back_to_peer_id() {
        // A DM binding (channel + peer_id, no channel_id) surfaces to the peer.
        let rule = BindingMatchRule {
            channel: Some("discord".to_string()),
            peer_id: Some("1086446153098342510".to_string()),
            ..Default::default()
        };
        assert_eq!(
            rule.surface_route().as_deref(),
            Some("discord:1086446153098342510")
        );
    }

    #[test]
    fn test_surface_route_none_without_channel_or_recipient() {
        // No channel → nothing to post to, even with a recipient present.
        let no_channel = BindingMatchRule {
            channel_id: Some("123".to_string()),
            ..Default::default()
        };
        assert_eq!(no_channel.surface_route(), None);
        // Channel but no concrete recipient (channel-only fallback) → None:
        // a bindingless-in-practice rule stays pure fire-and-forget.
        let no_recipient = BindingMatchRule {
            channel: Some("discord".to_string()),
            ..Default::default()
        };
        assert_eq!(no_recipient.surface_route(), None);
    }

    #[test]
    fn test_agent_binding_deny_unknown_fields() {
        // A typo at the AgentBinding level (`match_rules` plural instead of
        // `match_rule`) must fail config load — silent default would make the
        // binding a wildcard.
        let toml_str = r#"
            agent = "x"
            [match_rules]
            channel = "discord"
        "#;
        let result: Result<AgentBinding, _> = toml::from_str(toml_str);
        assert!(
            result.is_err(),
            "expected deny_unknown_fields rejection, got Ok"
        );
    }

    #[test]
    fn test_validate_warns_channel_id_without_channel() {
        let mut config = KernelConfig::default();
        config.bindings.push(AgentBinding {
            agent: "ghost".to_string(),
            match_rule: BindingMatchRule {
                channel_id: Some("99999".to_string()),
                ..Default::default()
            },
        });
        let warnings = config.validate();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("channel_id") && w.contains("without channel")),
            "expected channel_id-without-channel warning, got: {:?}",
            warnings
        );
    }

    #[test]
    fn test_validate_warns_channel_id_for_unsupported_adapter() {
        // Reddit's `platform_id` is the post author, not a subreddit; no
        // per-conversation channel_id, so the binding can never match.
        let mut config = KernelConfig::default();
        config.bindings.push(AgentBinding {
            agent: "ghost".to_string(),
            match_rule: BindingMatchRule {
                channel: Some("reddit".to_string()),
                channel_id: Some("r/something".to_string()),
                ..Default::default()
            },
        });
        let warnings = config.validate();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("reddit") && w.contains("does not populate")),
            "expected unsupported-adapter warning, got: {:?}",
            warnings
        );
    }

    #[test]
    fn test_validate_no_warning_for_supported_adapters() {
        // Discord, Slack, Telegram all overload platform_id as the channel ID —
        // these must not warn.
        for ch in ["discord", "slack", "telegram"] {
            let mut config = KernelConfig::default();
            config.bindings.push(AgentBinding {
                agent: "ok".to_string(),
                match_rule: BindingMatchRule {
                    channel: Some(ch.to_string()),
                    channel_id: Some("X".to_string()),
                    ..Default::default()
                },
            });
            let warnings = config.validate();
            assert!(
                !warnings.iter().any(|w| w.contains("does not populate")),
                "did not expect channel_id-coverage warning for {}, got: {:?}",
                ch,
                warnings
            );
        }
    }

    #[test]
    fn test_discord_config_defaults() {
        let dc = DiscordConfig::default();
        assert_eq!(dc.bot_token_env, "DISCORD_BOT_TOKEN");
        assert!(dc.allowed_guilds.is_empty());
        assert_eq!(dc.intents, 37377);
        assert!(dc.ignore_bots);
    }

    #[test]
    fn test_discord_config_ignore_bots_deserialization() {
        let toml_str = r#"
            bot_token_env = "DISCORD_BOT_TOKEN"
            ignore_bots = false
        "#;
        let dc: DiscordConfig = toml::from_str(toml_str).unwrap();
        assert!(!dc.ignore_bots);

        // Default (field omitted) should be true
        let toml_str2 = r#"
            bot_token_env = "DISCORD_BOT_TOKEN"
        "#;
        let dc2: DiscordConfig = toml::from_str(toml_str2).unwrap();
        assert!(dc2.ignore_bots);
    }

    #[test]
    fn test_discord_config_free_response_channels_deserialization() {
        // Test with free_response_channels as list of strings
        let toml_str = r#"
            bot_token_env = "DISCORD_BOT_TOKEN"
            free_response_channels = ["123456789", "987654321"]
        "#;
        let dc: DiscordConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(dc.free_response_channels.len(), 2);
        assert_eq!(dc.free_response_channels[0], "123456789");
        assert_eq!(dc.free_response_channels[1], "987654321");

        // Test default (empty list)
        let toml_str2 = r#"
            bot_token_env = "DISCORD_BOT_TOKEN"
        "#;
        let dc2: DiscordConfig = toml::from_str(toml_str2).unwrap();
        assert!(dc2.free_response_channels.is_empty());
    }

    #[test]
    fn test_slack_config_defaults() {
        let sl = SlackConfig::default();
        assert_eq!(sl.app_token_env, "SLACK_APP_TOKEN");
        assert_eq!(sl.bot_token_env, "SLACK_BOT_TOKEN");
        assert!(sl.allowed_channels.is_empty());
    }

    #[test]
    fn test_validate_no_channels() {
        let config = KernelConfig::default();
        let warnings = config.validate();
        assert!(warnings.is_empty());
    }

    #[test]
    fn test_kernel_mode_default() {
        let mode = KernelMode::default();
        assert_eq!(mode, KernelMode::Default);
    }

    #[test]
    fn test_kernel_mode_serde() {
        let stable = KernelMode::Stable;
        let json = serde_json::to_string(&stable).unwrap();
        assert_eq!(json, "\"stable\"");
        let back: KernelMode = serde_json::from_str(&json).unwrap();
        assert_eq!(back, KernelMode::Stable);
    }

    #[test]
    fn test_user_config_serde() {
        let uc = UserConfig {
            name: "Alice".to_string(),
            role: "owner".to_string(),
            channel_bindings: {
                let mut m = std::collections::HashMap::new();
                m.insert("telegram".to_string(), "123456".to_string());
                m
            },
            api_key_hash: None,
        };
        let json = serde_json::to_string(&uc).unwrap();
        let back: UserConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.name, "Alice");
        assert_eq!(back.role, "owner");
        assert_eq!(back.channel_bindings.get("telegram").unwrap(), "123456");
    }

    #[test]
    fn test_config_with_mode_and_language() {
        let config = KernelConfig {
            mode: KernelMode::Stable,
            language: "ar".to_string(),
            ..Default::default()
        };
        assert_eq!(config.mode, KernelMode::Stable);
        assert_eq!(config.language, "ar");
    }

    #[test]
    fn test_validate_missing_env_vars() {
        let mut config = KernelConfig::default();
        config.channels.discord = Some(DiscordConfig {
            bot_token_env: "OPENFANG_TEST_NONEXISTENT_VAR_DC".to_string(),
            ..Default::default()
        });
        let warnings = config.validate();
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("Discord"));
    }

    #[test]
    fn test_whatsapp_config_defaults() {
        let wa = WhatsAppConfig::default();
        assert_eq!(wa.access_token_env, "WHATSAPP_ACCESS_TOKEN");
        assert_eq!(wa.webhook_port, 8443);
        assert!(wa.allowed_users.is_empty());
    }

    #[test]
    fn test_signal_config_defaults() {
        let sig = SignalConfig::default();
        assert_eq!(sig.api_url, "http://localhost:8080");
        assert!(sig.phone_number.is_empty());
    }

    #[test]
    fn test_matrix_config_defaults() {
        let mx = MatrixConfig::default();
        assert_eq!(mx.homeserver_url, "https://matrix.org");
        assert_eq!(mx.access_token_env, "MATRIX_ACCESS_TOKEN");
        // MSC2918 refresh token env defaults to None; operators opt in via
        // `refresh_token_env = "MATRIX_REFRESH_TOKEN"` in config.toml.
        assert!(mx.refresh_token_env.is_none());
        assert!(mx.allowed_rooms.is_empty());
    }

    #[test]
    fn test_email_config_defaults() {
        let em = EmailConfig::default();
        assert_eq!(em.imap_port, 993);
        assert_eq!(em.smtp_port, 587);
        assert_eq!(em.password_env, "EMAIL_PASSWORD");
        assert_eq!(em.folders, vec!["INBOX".to_string()]);
    }

    #[test]
    fn test_whatsapp_config_serde() {
        let wa = WhatsAppConfig {
            phone_number_id: "12345".to_string(),
            ..Default::default()
        };
        let json = serde_json::to_string(&wa).unwrap();
        let back: WhatsAppConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.phone_number_id, "12345");
    }

    #[test]
    fn test_matrix_config_serde() {
        let mx = MatrixConfig {
            user_id: "@bot:matrix.org".to_string(),
            ..Default::default()
        };
        let json = serde_json::to_string(&mx).unwrap();
        let back: MatrixConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.user_id, "@bot:matrix.org");
    }

    #[test]
    fn test_channels_config_with_new_channels() {
        let config = KernelConfig {
            channels: ChannelsConfig {
                whatsapp: Some(WhatsAppConfig::default()),
                signal: Some(SignalConfig::default()),
                matrix: Some(MatrixConfig::default()),
                email: Some(EmailConfig::default()),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(config.channels.whatsapp.is_some());
        assert!(config.channels.signal.is_some());
        assert!(config.channels.matrix.is_some());
        assert!(config.channels.email.is_some());
    }

    #[test]
    fn test_teams_config_defaults() {
        let t = TeamsConfig::default();
        assert_eq!(t.app_password_env, "TEAMS_APP_PASSWORD");
        assert_eq!(t.webhook_port, 3978);
        assert!(t.allowed_tenants.is_empty());
    }

    #[test]
    fn test_mattermost_config_defaults() {
        let m = MattermostConfig::default();
        assert_eq!(m.token_env, "MATTERMOST_TOKEN");
        assert!(m.server_url.is_empty());
    }

    #[test]
    fn test_irc_config_defaults() {
        let irc = IrcConfig::default();
        assert_eq!(irc.server, "irc.libera.chat");
        assert_eq!(irc.port, 6667);
        assert_eq!(irc.nick, "openfang");
        assert!(!irc.use_tls);
    }

    #[test]
    fn test_google_chat_config_defaults() {
        let gc = GoogleChatConfig::default();
        assert_eq!(gc.service_account_env, "GOOGLE_CHAT_SERVICE_ACCOUNT");
        assert_eq!(gc.webhook_port, 8444);
    }

    #[test]
    fn test_twitch_config_defaults() {
        let tw = TwitchConfig::default();
        assert_eq!(tw.oauth_token_env, "TWITCH_OAUTH_TOKEN");
        assert_eq!(tw.nick, "openfang");
    }

    #[test]
    fn test_rocketchat_config_defaults() {
        let rc = RocketChatConfig::default();
        assert_eq!(rc.token_env, "ROCKETCHAT_TOKEN");
        assert!(rc.server_url.is_empty());
    }

    #[test]
    fn test_zulip_config_defaults() {
        let z = ZulipConfig::default();
        assert_eq!(z.api_key_env, "ZULIP_API_KEY");
        assert!(z.bot_email.is_empty());
    }

    #[test]
    fn test_xmpp_config_defaults() {
        let x = XmppConfig::default();
        assert_eq!(x.password_env, "XMPP_PASSWORD");
        assert_eq!(x.port, 5222);
        assert!(x.rooms.is_empty());
    }

    #[test]
    fn test_all_new_channel_configs_serde() {
        let config = KernelConfig {
            channels: ChannelsConfig {
                teams: Some(TeamsConfig::default()),
                mattermost: Some(MattermostConfig::default()),
                irc: Some(IrcConfig::default()),
                google_chat: Some(GoogleChatConfig::default()),
                twitch: Some(TwitchConfig::default()),
                rocketchat: Some(RocketChatConfig::default()),
                zulip: Some(ZulipConfig::default()),
                xmpp: Some(XmppConfig::default()),
                ..Default::default()
            },
            ..Default::default()
        };
        let toml_str = toml::to_string_pretty(&config).unwrap();
        let back: KernelConfig = toml::from_str(&toml_str).unwrap();
        assert!(back.channels.teams.is_some());
        assert!(back.channels.mattermost.is_some());
        assert!(back.channels.irc.is_some());
        assert!(back.channels.google_chat.is_some());
        assert!(back.channels.twitch.is_some());
        assert!(back.channels.rocketchat.is_some());
        assert!(back.channels.zulip.is_some());
        assert!(back.channels.xmpp.is_some());
    }

    #[test]
    fn test_channel_overrides_defaults() {
        let ov = ChannelOverrides::default();
        assert_eq!(ov.dm_policy, DmPolicy::Respond);
        assert_eq!(ov.group_policy, GroupPolicy::MentionOnly);
        assert_eq!(ov.rate_limit_per_user, 0);
        assert!(!ov.threading);
        assert!(ov.output_format.is_none());
        assert!(ov.model.is_none());
        assert!(ov.lifecycle_reactions);
    }

    #[test]
    fn test_fallback_config_serde_roundtrip() {
        let fb = FallbackProviderConfig {
            provider: "ollama".to_string(),
            model: "llama3.2:latest".to_string(),
            api_key_env: String::new(),
            base_url: None,
            subprocess_timeout_secs: None,
        };
        let json = serde_json::to_string(&fb).unwrap();
        let back: FallbackProviderConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.provider, "ollama");
        assert_eq!(back.model, "llama3.2:latest");
        assert!(back.api_key_env.is_empty());
        assert!(back.base_url.is_none());
        assert!(back.subprocess_timeout_secs.is_none());
    }

    #[test]
    fn test_fallback_config_default_empty() {
        let config = KernelConfig::default();
        assert!(config.fallback_providers.is_empty());
    }

    #[test]
    fn test_fallback_config_in_toml() {
        let toml_str = r#"
            [[fallback_providers]]
            provider = "ollama"
            model = "llama3.2:latest"

            [[fallback_providers]]
            provider = "groq"
            model = "llama-3.3-70b-versatile"
            api_key_env = "GROQ_API_KEY"
        "#;
        let config: KernelConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.fallback_providers.len(), 2);
        assert_eq!(config.fallback_providers[0].provider, "ollama");
        assert_eq!(config.fallback_providers[1].provider, "groq");
    }

    /// `subprocess_timeout_secs` round-trips through TOML on both
    /// `[default_model]` and `[[fallback_providers]]`. This is the contract
    /// the kernel relies on to honor operator-set timeouts at driver
    /// construction time.
    #[test]
    fn test_subprocess_timeout_secs_in_toml() {
        let toml_str = r#"
            [default_model]
            provider = "claude-code"
            model = "claude-sonnet-4-20250514"
            api_key_env = "ANTHROPIC_API_KEY"
            subprocess_timeout_secs = 600

            [[fallback_providers]]
            provider = "claude-code"
            model = "claude-haiku-4-20250514"
            subprocess_timeout_secs = 180

            [[fallback_providers]]
            provider = "ollama"
            model = "llama3.2:latest"
        "#;
        let config: KernelConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.default_model.subprocess_timeout_secs, Some(600));
        assert_eq!(
            config.fallback_providers[0].subprocess_timeout_secs,
            Some(180)
        );
        // Omitted on the second fallback → None (backward compat).
        assert_eq!(config.fallback_providers[1].subprocess_timeout_secs, None);
    }

    /// Configs that predate this field must still parse cleanly — ensures
    /// the rollout doesn't break anyone with an existing config.toml.
    #[test]
    fn test_subprocess_timeout_secs_omitted_defaults_to_none() {
        let toml_str = r#"
            [default_model]
            provider = "anthropic"
            model = "claude-sonnet-4-20250514"
            api_key_env = "ANTHROPIC_API_KEY"

            [[fallback_providers]]
            provider = "ollama"
            model = "llama3.2:latest"
        "#;
        let config: KernelConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.default_model.subprocess_timeout_secs, None);
        assert_eq!(config.fallback_providers[0].subprocess_timeout_secs, None);
    }

    #[test]
    fn test_channel_overrides_serde() {
        let ov = ChannelOverrides {
            dm_policy: DmPolicy::Ignore,
            group_policy: GroupPolicy::CommandsOnly,
            rate_limit_per_user: 10,
            threading: true,
            output_format: Some(OutputFormat::TelegramHtml),
            ..Default::default()
        };
        let json = serde_json::to_string(&ov).unwrap();
        let back: ChannelOverrides = serde_json::from_str(&json).unwrap();
        assert_eq!(back.dm_policy, DmPolicy::Ignore);
        assert_eq!(back.group_policy, GroupPolicy::CommandsOnly);
        assert_eq!(back.rate_limit_per_user, 10);
        assert!(back.threading);
        assert_eq!(back.output_format, Some(OutputFormat::TelegramHtml));
        // lifecycle_reactions defaults to true via ..Default::default()
        assert!(back.lifecycle_reactions);
    }

    #[test]
    fn test_channel_overrides_lifecycle_reactions_disabled() {
        let json = r#"{"lifecycle_reactions": false}"#;
        let ov: ChannelOverrides = serde_json::from_str(json).unwrap();
        assert!(!ov.lifecycle_reactions);
        // Other fields should have their defaults
        assert_eq!(ov.dm_policy, DmPolicy::Respond);
        assert!(ov.model.is_none());
    }

    #[test]
    fn test_channel_overrides_lifecycle_reactions_missing_defaults_true() {
        let json = r#"{}"#;
        let ov: ChannelOverrides = serde_json::from_str(json).unwrap();
        assert!(ov.lifecycle_reactions);
    }

    #[test]
    fn test_clamp_bounds_zero_browser_timeout() {
        let mut config = KernelConfig::default();
        config.browser.timeout_secs = 0;
        config.clamp_bounds();
        assert_eq!(config.browser.timeout_secs, 30);
    }

    #[test]
    fn test_clamp_bounds_excessive_browser_sessions() {
        let mut config = KernelConfig::default();
        config.browser.max_sessions = 999;
        config.clamp_bounds();
        assert_eq!(config.browser.max_sessions, 100);
    }

    #[test]
    fn test_clamp_bounds_zero_fetch_bytes() {
        let mut config = KernelConfig::default();
        config.web.fetch.max_response_bytes = 0;
        config.clamp_bounds();
        assert_eq!(config.web.fetch.max_response_bytes, 5_000_000);
    }

    #[test]
    fn test_clamp_bounds_zero_fetch_timeout() {
        let mut config = KernelConfig::default();
        config.web.fetch.timeout_secs = 0;
        config.clamp_bounds();
        assert_eq!(config.web.fetch.timeout_secs, 30);
    }

    #[test]
    fn test_clamp_bounds_defaults_unchanged() {
        let mut config = KernelConfig::default();
        let browser_timeout = config.browser.timeout_secs;
        let browser_sessions = config.browser.max_sessions;
        let fetch_bytes = config.web.fetch.max_response_bytes;
        let fetch_timeout = config.web.fetch.timeout_secs;
        config.clamp_bounds();
        assert_eq!(config.browser.timeout_secs, browser_timeout);
        assert_eq!(config.browser.max_sessions, browser_sessions);
        assert_eq!(config.web.fetch.max_response_bytes, fetch_bytes);
        assert_eq!(config.web.fetch.timeout_secs, fetch_timeout);
        // 150K chars must survive clamping — it is the shipped default.
        assert_eq!(config.browser.max_content_chars, 150_000);
    }

    #[test]
    fn test_browser_max_content_chars_is_configurable_and_clamped() {
        let cfg: BrowserConfig = toml::from_str("max_content_chars = 200000").unwrap();
        assert_eq!(cfg.max_content_chars, 200_000);

        // Zero would return an empty page for every read.
        let mut config = KernelConfig::default();
        config.browser.max_content_chars = 0;
        config.clamp_bounds();
        assert_eq!(config.browser.max_content_chars, 1_000);

        // And an absurd value is capped rather than blowing a context window.
        let mut config = KernelConfig::default();
        config.browser.max_content_chars = 50_000_000;
        config.clamp_bounds();
        assert_eq!(config.browser.max_content_chars, 1_000_000);
    }

    #[test]
    fn test_feishu_mode_defaults_to_websocket() {
        let toml_str = r#"
            [channels.feishu]
            app_id = "cli_test"
            app_secret_env = "FEISHU_APP_SECRET"
        "#;
        let config: KernelConfig = toml::from_str(toml_str).unwrap();
        let feishu = config.channels.feishu.unwrap();
        assert_eq!(feishu.mode, FeishuMode::Websocket);
    }

    #[test]
    fn test_feishu_mode_parses_websocket() {
        let toml_str = r#"
            [channels.feishu]
            app_id = "cli_test"
            app_secret_env = "FEISHU_APP_SECRET"
            mode = "websocket"
        "#;
        let config: KernelConfig = toml::from_str(toml_str).unwrap();
        let feishu = config.channels.feishu.unwrap();
        assert_eq!(feishu.mode, FeishuMode::Websocket);
    }

    #[test]
    fn test_resolve_api_key_env_convention() {
        let config = KernelConfig::default();
        // Unknown provider falls back to convention
        assert_eq!(config.resolve_api_key_env("nvidia"), "NVIDIA_API_KEY");
        assert_eq!(config.resolve_api_key_env("my-custom"), "MY_CUSTOM_API_KEY");
    }

    #[test]
    fn test_resolve_api_key_env_explicit_mapping() {
        let mut config = KernelConfig::default();
        config
            .provider_api_keys
            .insert("nvidia".to_string(), "NIM_KEY".to_string());
        // Explicit mapping takes precedence over convention
        assert_eq!(config.resolve_api_key_env("nvidia"), "NIM_KEY");
    }

    #[test]
    fn test_resolve_api_key_env_auth_profiles() {
        let mut config = KernelConfig::default();
        config.auth_profiles.insert(
            "nvidia".to_string(),
            vec![AuthProfile {
                name: "primary".to_string(),
                api_key_env: "NVIDIA_PRIMARY_KEY".to_string(),
                priority: 0,
            }],
        );
        // Auth profiles take precedence over convention (but not explicit mapping)
        assert_eq!(config.resolve_api_key_env("nvidia"), "NVIDIA_PRIMARY_KEY");
    }

    #[test]
    fn test_resolve_api_key_env_explicit_over_auth_profile() {
        let mut config = KernelConfig::default();
        config
            .provider_api_keys
            .insert("nvidia".to_string(), "NIM_KEY".to_string());
        config.auth_profiles.insert(
            "nvidia".to_string(),
            vec![AuthProfile {
                name: "primary".to_string(),
                api_key_env: "NVIDIA_PRIMARY_KEY".to_string(),
                priority: 0,
            }],
        );
        // Explicit mapping wins over auth profiles
        assert_eq!(config.resolve_api_key_env("nvidia"), "NIM_KEY");
    }

    #[test]
    fn test_provider_api_keys_toml_roundtrip() {
        let toml_str = r#"
            [provider_api_keys]
            nvidia = "NVIDIA_NIM_KEY"
            azure = "AZURE_OPENAI_KEY"
        "#;
        let config: KernelConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.provider_api_keys.len(), 2);
        assert_eq!(
            config.provider_api_keys.get("nvidia").unwrap(),
            "NVIDIA_NIM_KEY"
        );
        assert_eq!(
            config.provider_api_keys.get("azure").unwrap(),
            "AZURE_OPENAI_KEY"
        );
    }

    #[test]
    fn test_watchdog_config_defaults() {
        let c = KernelConfig::default();
        assert_eq!(c.watchdog.llm_call_timeout_secs, 240);
        assert_eq!(c.watchdog.mcp_tool_timeout_secs, 120);
        assert_eq!(c.watchdog.stream_idle_timeout_secs, 180);
    }

    #[test]
    fn test_watchdog_config_from_toml() {
        let toml_str = r#"
            [watchdog]
            llm_call_timeout_secs = 180
            mcp_tool_timeout_secs = 0
            stream_idle_timeout_secs = 90
        "#;
        let c: KernelConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(c.watchdog.llm_call_timeout_secs, 180);
        assert_eq!(c.watchdog.mcp_tool_timeout_secs, 0);
        assert_eq!(c.watchdog.stream_idle_timeout_secs, 90);
    }

    #[test]
    fn test_agent_wake_config_defaults() {
        let c = KernelConfig::default();
        assert_eq!(c.agent_wake.emit_max, 120);
        assert_eq!(c.agent_wake.tree_budget_max, 40);
        assert_eq!(c.agent_wake.window_secs, 60);
        assert_eq!(c.agent_wake.max_inflight, 8);
        assert_eq!(c.agent_wake.per_caller_max, 4);
        assert_eq!(c.agent_wake.stale_wake_secs, 3600);
    }

    #[test]
    fn test_convert_config_defaults() {
        let c = KernelConfig::default();
        assert_eq!(c.convert.default_timeout_secs, 120);
        assert_eq!(c.convert.max_timeout_secs, 600);
    }

    #[test]
    fn test_convert_config_from_toml() {
        let toml_str = r#"
            [convert]
            default_timeout_secs = 45
            max_timeout_secs = 300
        "#;
        let c: KernelConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(c.convert.default_timeout_secs, 45);
        assert_eq!(c.convert.max_timeout_secs, 300);
    }

    #[test]
    fn convert_timeout_undeclared_uses_operator_default() {
        let c = ConvertConfig::default();
        assert_eq!(c.resolve_timeout(None), (120, None));
    }

    #[test]
    fn convert_timeout_declared_within_band_is_honored_verbatim() {
        let c = ConvertConfig::default();
        assert_eq!(c.resolve_timeout(Some(300)), (300, None));
    }

    #[test]
    fn convert_timeout_above_ceiling_is_clamped_and_discloses_the_request() {
        // Clamp-and-disclose, same contract as the ANAI-201 deadline band: the
        // caller gets BOTH numbers so a silently-shortened conversion is
        // impossible to mistake for one that simply ran long.
        let c = ConvertConfig::default();
        assert_eq!(c.resolve_timeout(Some(9000)), (600, Some(9000)));
    }

    #[test]
    fn convert_timeout_zero_means_undeclared_not_instant_expiry() {
        let c = ConvertConfig::default();
        assert_eq!(c.resolve_timeout(Some(0)), (120, None));
    }

    #[test]
    fn convert_timeout_floors_a_zeroed_operator_policy() {
        // A `0` in [convert] must not make every conversion fail instantly.
        let c = ConvertConfig {
            default_timeout_secs: 0,
            max_timeout_secs: 0,
        };
        assert_eq!(c.resolve_timeout(None), (1, None));
        assert_eq!(c.resolve_timeout(Some(30)), (1, Some(30)));
    }

    #[test]
    fn convert_default_is_clamped_by_the_ceiling() {
        // An operator default above their own ceiling resolves to the ceiling
        // rather than quietly exceeding it.
        let c = ConvertConfig {
            default_timeout_secs: 900,
            max_timeout_secs: 300,
        };
        assert_eq!(c.resolve_timeout(None), (300, None));
    }

    #[test]
    fn test_agent_wake_config_from_toml() {
        let toml_str = r#"
            [agent_wake]
            emit_max = 200
            tree_budget_max = 80
            window_secs = 30
            max_inflight = 16
            per_caller_max = 6
            stale_wake_secs = 900
        "#;
        let c: KernelConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(c.agent_wake.emit_max, 200);
        assert_eq!(c.agent_wake.tree_budget_max, 80);
        assert_eq!(c.agent_wake.window_secs, 30);
        assert_eq!(c.agent_wake.max_inflight, 16);
        assert_eq!(c.agent_wake.per_caller_max, 6);
        assert_eq!(c.agent_wake.stale_wake_secs, 900);
    }

    #[test]
    fn test_context_config_defaults_to_the_compiled_ratio() {
        // ANAI-260 step 2 ships behaviour-identical: the shipped default must
        // equal the compactor's compiled trigger, so landing the knob moves
        // nothing until an operator turns it.
        let c = KernelConfig::default();
        assert_eq!(c.context.working_set_ratio, 0.70);
    }

    /// ANAI-278, same discipline: the shipped floor must equal the compiled
    /// one, so landing the knob is not itself the experiment.
    #[test]
    fn test_count_trigger_floor_defaults_to_the_compiled_value() {
        let c = KernelConfig::default();
        assert_eq!(c.context.count_trigger_min_token_ratio, 0.25);
    }

    /// And it must be settable on its own — `[context]` is `serde(default)`,
    /// so writing one field may not reset the other.
    #[test]
    fn test_count_trigger_floor_from_toml_leaves_the_token_trigger_alone() {
        let c: KernelConfig = toml::from_str(
            r#"
            [context]
            count_trigger_min_token_ratio = 0.35
        "#,
        )
        .unwrap();
        assert_eq!(c.context.count_trigger_min_token_ratio, 0.35);
        assert_eq!(c.context.working_set_ratio, 0.70);
    }

    #[test]
    fn test_context_config_absent_section_uses_defaults() {
        let c: KernelConfig = toml::from_str("").unwrap();
        assert_eq!(c.context.working_set_ratio, 0.70);
    }

    #[test]
    fn test_context_config_from_toml() {
        let toml_str = r#"
            [context]
            working_set_ratio = 0.40
        "#;
        let c: KernelConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(c.context.working_set_ratio, 0.40);
    }

    // -- [context.prompt_budgets]

    #[test]
    fn prompt_budgets_absent_are_the_compiled_defaults() {
        let c: KernelConfig = toml::from_str("").unwrap();
        assert_eq!(c.context.prompt_budgets, PromptBudgetsConfig::DEFAULT);
        assert!(c.context.prompt_budgets.errors().is_empty());
        assert!(c.context.prompt_budgets.overrides().is_empty());
    }

    #[test]
    fn prompt_budgets_override_one_field_and_keep_the_rest() {
        let c: KernelConfig = toml::from_str(
            r#"
            [context.prompt_budgets]
            user_md = 6000
        "#,
        )
        .unwrap();
        let b = c.context.prompt_budgets.effective();
        assert_eq!(b.user_md, 6000);
        assert_eq!(
            PromptBudgetsConfig {
                user_md: PromptBudgetsConfig::DEFAULT.user_md,
                ..b
            },
            PromptBudgetsConfig::DEFAULT
        );
        assert_eq!(
            c.context.prompt_budgets.overrides(),
            vec![("user_md", 6000)]
        );
        // The other [context] keys are untouched by the nested table.
        assert_eq!(c.context.working_set_ratio, 0.70);
    }

    #[test]
    fn prompt_budget_zero_is_refused_and_falls_back() {
        let b = PromptBudgetsConfig {
            soul_md: 0,
            ..PromptBudgetsConfig::DEFAULT
        };
        assert_eq!(b.effective().soul_md, PromptBudgetsConfig::DEFAULT.soul_md);
        let errs = b.errors();
        assert_eq!(errs.len(), 1);
        assert!(errs[0].contains("soul_md = 0"), "{errs:?}");
        assert!(b.overrides().is_empty());
    }

    #[test]
    fn prompt_budget_above_the_read_ceiling_is_refused_and_falls_back() {
        let over = PromptBudgetsConfig::MAX + 1;
        let b = PromptBudgetsConfig {
            memory_md: over,
            ..PromptBudgetsConfig::DEFAULT
        };
        assert_eq!(
            b.effective().memory_md,
            PromptBudgetsConfig::DEFAULT.memory_md
        );
        assert_eq!(b.errors().len(), 1);
    }

    #[test]
    fn prompt_budget_bounds_are_inclusive() {
        let b = PromptBudgetsConfig {
            user_md: PromptBudgetsConfig::MINIMUM.user_md,
            agents_md: PromptBudgetsConfig::MAX,
            ..PromptBudgetsConfig::DEFAULT
        };
        assert!(b.errors().is_empty());
        assert_eq!(b.effective(), b);
    }

    #[test]
    fn prompt_budget_below_its_minimum_is_refused_and_falls_back() {
        let b = PromptBudgetsConfig {
            user_md: PromptBudgetsConfig::MINIMUM.user_md - 1,
            ..PromptBudgetsConfig::DEFAULT
        };
        assert_eq!(b.effective().user_md, PromptBudgetsConfig::DEFAULT.user_md);
        let errs = b.errors();
        assert_eq!(errs.len(), 1);
        assert!(
            errs[0].contains("user_md = 1499 is outside 1500.."),
            "{errs:?}"
        );
    }

    #[test]
    fn rules_md_cannot_be_lowered_below_its_default() {
        let d = PromptBudgetsConfig::DEFAULT.rules_md;
        let lowered = PromptBudgetsConfig {
            rules_md: d - 1,
            ..PromptBudgetsConfig::DEFAULT
        };
        assert_eq!(lowered.effective().rules_md, d);
        let errs = lowered.errors();
        assert_eq!(errs.len(), 1);
        assert!(
            errs[0].contains("rules_md = 19999 cannot be lowered below its default 20000"),
            "{errs:?}"
        );
        let raised = PromptBudgetsConfig {
            rules_md: d + 1,
            ..PromptBudgetsConfig::DEFAULT
        };
        assert_eq!(raised.effective().rules_md, d + 1);
        assert!(raised.errors().is_empty());
    }

    #[test]
    fn lowered_lists_only_accepted_cuts_below_the_default() {
        let b = PromptBudgetsConfig {
            user_md: 2_000,                                    // accepted cut
            soul_md: PromptBudgetsConfig::MINIMUM.soul_md - 1, // refused, default live
            agents_md: 20_000,                                 // raise, not a cut
            ..PromptBudgetsConfig::DEFAULT
        };
        assert_eq!(b.lowered(), vec![("user_md", 2_000, 3_000)]);
        assert!(PromptBudgetsConfig::DEFAULT.lowered().is_empty());
    }

    #[test]
    fn every_minimum_is_positive_and_at_most_its_default() {
        let (d, m) = (
            PromptBudgetsConfig::DEFAULT.values(),
            PromptBudgetsConfig::MINIMUM.values(),
        );
        for i in 0..d.len() {
            assert!(m[i].1 > 0 && m[i].1 <= d[i].1, "{}", d[i].0);
        }
    }

    // -- [recall] kind-aware ranking (ANAI-233)

    #[test]
    fn test_recall_config_lands_inert() {
        // The switch ships off, so landing ANAI-233 changes no behaviour and
        // the operator flips it on a second bounce.
        let c = KernelConfig::default();
        assert!(!c.recall_config().kind_weights_enabled);
        assert_eq!(c.recall_config().summary_weight, 1.25);
        assert_eq!(c.recall_config().fact_weight, 1.0);
    }

    // -- ANAI-280: nested config sections, old spellings still honoured

    /// Both spellings must parse to the same values. This is the guard
    /// against the silent-revert failure: `KernelConfig` has no
    /// `deny_unknown_fields`, so a hard rename would leave an old file
    /// parsing cleanly into compiled defaults with no error anywhere.
    #[test]
    fn nested_and_root_spellings_resolve_equal() {
        let nested: KernelConfig = toml::from_str(
            r#"
            [memory.recall]
            kind_weights_enabled = true
            summary_weight = 1.05

            [memory.fact_staleness]
            volatile_days = 0.5

            [context.turn_context]
            roster = true
        "#,
        )
        .unwrap();
        let root: KernelConfig = toml::from_str(
            r#"
            [recall]
            kind_weights_enabled = true
            summary_weight = 1.05

            [fact_staleness]
            volatile_days = 0.5

            [turn_context]
            roster = true
        "#,
        )
        .unwrap();

        assert_eq!(nested.recall_config(), root.recall_config());
        assert_eq!(nested.fact_staleness_config(), root.fact_staleness_config());
        assert_eq!(nested.turn_context_config(), root.turn_context_config());

        // And the values are the operator's, not the compiled defaults.
        assert!(nested.recall_config().kind_weights_enabled);
        assert_eq!(nested.recall_config().summary_weight, 1.05);
        assert_eq!(nested.fact_staleness_config().volatile_days, 0.5);
        assert!(nested.turn_context_config().roster);
    }

    /// When an operator writes both, the nested spelling wins — otherwise
    /// migrating a file would be a two-step dance where deleting the old
    /// section is load-bearing.
    #[test]
    fn nested_spelling_outranks_the_root_one() {
        let c: KernelConfig = toml::from_str(
            "[recall]\nsummary_weight = 1.25\n\n[memory.recall]\nsummary_weight = 1.05\n",
        )
        .unwrap();
        assert_eq!(c.recall_config().summary_weight, 1.05);
    }

    /// A partial nested section keeps the compiled defaults for the keys it
    /// omits, exactly as the root spelling does.
    #[test]
    fn nested_partial_section_keeps_defaults() {
        let c: KernelConfig =
            toml::from_str("[memory.recall]\nkind_weights_enabled = true\n").unwrap();
        assert!(c.recall_config().kind_weights_enabled);
        assert_eq!(c.recall_config().summary_weight, 1.25);
        assert_eq!(c.recall_config().summary_slot_ratio, 0.6);
    }

    /// The boot warning fires for a root section an operator is relying on,
    /// and stays quiet for one they never wrote.
    #[test]
    fn deprecation_warns_only_for_a_root_section_in_use() {
        let empty: KernelConfig = toml::from_str("").unwrap();
        assert!(empty.deprecated_config_sections().is_empty());

        let migrated: KernelConfig =
            toml::from_str("[memory.recall]\nsummary_weight = 1.05\n").unwrap();
        assert!(migrated.deprecated_config_sections().is_empty());

        let legacy: KernelConfig = toml::from_str("[recall]\nsummary_weight = 1.05\n").unwrap();
        assert_eq!(
            legacy.deprecated_config_sections(),
            vec![("[recall]", "[memory.recall]")]
        );

        // Writing the root section with exactly the default values is not
        // "relying on" it: nothing is lost when the shim goes away.
        let default_valued: KernelConfig =
            toml::from_str("[recall]\nsummary_weight = 1.25\n").unwrap();
        assert!(default_valued.deprecated_config_sections().is_empty());
    }

    #[test]
    fn test_recall_config_lands_inert_via_accessor() {
        // The switch ships off, so landing ANAI-233 changes no behaviour and
        // the operator flips it on a second bounce.
        let c = KernelConfig::default();
        assert!(!c.recall.kind_weights_enabled);
        assert_eq!(c.recall.summary_weight, 1.25);
        assert_eq!(c.recall.fact_weight, 1.0);
    }

    #[test]
    fn test_recall_config_absent_section_uses_defaults() {
        let c: KernelConfig = toml::from_str("").unwrap();
        assert!(!c.recall.kind_weights_enabled);
        assert_eq!(c.recall.summary_weight, 1.25);
    }

    #[test]
    fn test_recall_config_from_toml() {
        let toml_str = r#"
            [recall]
            kind_weights_enabled = true
            summary_weight = 1.4
            fact_weight = 1.0
        "#;
        let c: KernelConfig = toml::from_str(toml_str).unwrap();
        assert!(c.recall.kind_weights_enabled);
        assert_eq!(c.recall.summary_weight, 1.4);
        assert_eq!(c.recall.fact_weight, 1.0);
    }

    /// A partial section must not silently reset the weights: an operator who
    /// flips only the switch gets the recommended values, not zeroes.
    #[test]
    fn test_recall_config_partial_section_keeps_defaults() {
        let c: KernelConfig = toml::from_str("[recall]\nkind_weights_enabled = true\n").unwrap();
        assert!(c.recall.kind_weights_enabled);
        assert_eq!(c.recall.summary_weight, 1.25);
        assert_eq!(c.recall.fact_weight, 1.0);
        // And the cap is not a weight: it stays in force when only the switch
        // is written, which is exactly the config an operator sweeping
        // `summary_weight` will have on disk.
        assert_eq!(c.recall.summary_slot_ratio, 0.6);
    }

    /// The slot cap ships **live**, unlike the weights — it bounds a
    /// behaviour that is already in production. `1.0` is its off-switch.
    #[test]
    fn test_recall_summary_slot_ratio_ships_live() {
        let c = KernelConfig::default();
        assert_eq!(c.recall.summary_slot_ratio, 0.6);
        assert!(
            c.recall.summary_slot_ratio < 1.0,
            "0.6 must actually cap something; 1.0 means no cap"
        );
        let c: KernelConfig = toml::from_str("").unwrap();
        assert_eq!(c.recall.summary_slot_ratio, 0.6);
    }

    #[test]
    fn test_recall_summary_slot_ratio_from_toml() {
        let c: KernelConfig = toml::from_str("[recall]\nsummary_slot_ratio = 1.0\n").unwrap();
        assert_eq!(c.recall.summary_slot_ratio, 1.0);
        // Untouched siblings keep their defaults.
        assert!(!c.recall.kind_weights_enabled);
        assert_eq!(c.recall.summary_weight, 1.25);
    }

    #[test]
    fn test_async_reply_config_defaults() {
        let c = KernelConfig::default();
        assert_eq!(c.async_reply.default_timeout_secs, 900);
        assert_eq!(c.async_reply.min_timeout_secs, 60);
        assert_eq!(c.async_reply.max_timeout_secs, 3600);
    }

    #[test]
    fn test_async_reply_config_from_toml() {
        let toml_str = r#"
            [async_reply]
            default_timeout_secs = 300
            min_timeout_secs = 30
            max_timeout_secs = 1800
        "#;
        let c: KernelConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(c.async_reply.default_timeout_secs, 300);
        assert_eq!(c.async_reply.min_timeout_secs, 30);
        assert_eq!(c.async_reply.max_timeout_secs, 1800);
    }

    /// A config file written before ANAI-201 has no `[async_reply]` section at
    /// all. It must still load — and land on the compiled defaults — or every
    /// existing deployment fails to boot on upgrade.
    #[test]
    fn test_async_reply_absent_section_uses_defaults() {
        let c: KernelConfig = toml::from_str("[agent_wake]\nemit_max = 200\n").unwrap();
        assert_eq!(c.agent_wake.emit_max, 200);
        assert_eq!(c.async_reply.default_timeout_secs, 900);
        assert_eq!(c.async_reply.min_timeout_secs, 60);
        assert_eq!(c.async_reply.max_timeout_secs, 3600);
    }

    /// Sync `agent_send` stays on unless the operator turns it off, including
    /// for every config file written before `[agent_messaging]` existed.
    #[test]
    fn test_agent_messaging_defaults_and_toml() {
        assert!(
            KernelConfig::default()
                .agent_messaging
                .sync_agent_send_enabled
        );
        let absent: KernelConfig = toml::from_str("[agent_wake]\nemit_max = 200\n").unwrap();
        assert!(absent.agent_messaging.sync_agent_send_enabled);
        let empty: KernelConfig = toml::from_str("[agent_messaging]\n").unwrap();
        assert!(empty.agent_messaging.sync_agent_send_enabled);
        let off: KernelConfig =
            toml::from_str("[agent_messaging]\nsync_agent_send_enabled = false\n").unwrap();
        assert!(!off.agent_messaging.sync_agent_send_enabled);
    }

    #[test]
    fn test_slack_config_unfurl_links_defaults_true() {
        let config: SlackConfig = toml::from_str("").unwrap();
        assert!(config.unfurl_links);
    }

    #[test]
    fn test_slack_config_unfurl_links_explicit_false() {
        let config: SlackConfig = toml::from_str("unfurl_links = false").unwrap();
        assert!(!config.unfurl_links);
    }

    #[test]
    fn test_slack_config_unfurl_links_explicit_true() {
        let config: SlackConfig = toml::from_str("unfurl_links = true").unwrap();
        assert!(config.unfurl_links);
    }

    #[test]
    fn test_heartbeat_settings_default() {
        let settings = HeartbeatSettings::default();
        assert_eq!(settings.default_timeout_secs, 180);
    }

    #[test]
    fn test_heartbeat_settings_deserialization() {
        let toml_str = r#"default_timeout_secs = 600"#;
        let settings: HeartbeatSettings = toml::from_str(toml_str).unwrap();
        assert_eq!(settings.default_timeout_secs, 600);
    }

    #[test]
    fn test_heartbeat_settings_omitted_uses_default() {
        // When [heartbeat] section is omitted entirely, KernelConfig should use defaults
        let toml_str = r#"
            log_level = "debug"
        "#;
        let config: KernelConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.heartbeat.default_timeout_secs, 180);
    }

    #[test]
    fn test_heartbeat_settings_in_kernel_config() {
        let toml_str = r#"
            [heartbeat]
            default_timeout_secs = 300
        "#;
        let config: KernelConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.heartbeat.default_timeout_secs, 300);
    }

    // ── Issue #1169: shell_env_passthrough on ExecPolicy ──────────────

    #[test]
    fn test_exec_policy_passthrough_default_empty() {
        let policy = ExecPolicy::default();
        assert!(policy.shell_env_passthrough.is_empty());
    }

    #[test]
    fn test_exec_policy_passthrough_deserializes() {
        let toml_str = r#"
mode = "full"
shell_env_passthrough = ["TZ", "GOG_ACCOUNT"]
"#;
        let policy: ExecPolicy = toml::from_str(toml_str).unwrap();
        assert_eq!(policy.shell_env_passthrough, vec!["TZ", "GOG_ACCOUNT"]);
    }

    #[test]
    fn test_exec_policy_passthrough_alias_env_passthrough() {
        // Backwards-compat alias from the issue body (#1169).
        let toml_str = r#"
mode = "full"
env_passthrough = ["TZ", "GOG_ACCOUNT"]
"#;
        let policy: ExecPolicy = toml::from_str(toml_str).unwrap();
        assert_eq!(policy.shell_env_passthrough, vec!["TZ", "GOG_ACCOUNT"]);
    }

    #[test]
    fn test_exec_policy_passthrough_alias_env_allowlist() {
        // Backwards-compat alias from the issue body (#1169).
        let toml_str = r#"
mode = "full"
env_allowlist = ["TZ", "HOME"]
"#;
        let policy: ExecPolicy = toml::from_str(toml_str).unwrap();
        assert_eq!(policy.shell_env_passthrough, vec!["TZ", "HOME"]);
    }

    #[test]
    fn test_exec_policy_passthrough_wildcard() {
        let toml_str = r#"
mode = "full"
shell_env_passthrough = ["*"]
"#;
        let policy: ExecPolicy = toml::from_str(toml_str).unwrap();
        assert_eq!(policy.shell_env_passthrough, vec!["*"]);
    }

    // ── F2: file_policy hard-floor inheritance ────────────────────────

    fn frule(path: &str, tier: FileAccessTier) -> FileRule {
        FileRule {
            path: path.to_string(),
            tier,
        }
    }

    #[test]
    fn file_access_tier_floor_picks_more_restrictive() {
        use FileAccessTier::{Deny, Prompt, Read, Write};
        assert_eq!(Write.floor(Read), Read);
        assert_eq!(Read.floor(Write), Read);
        assert_eq!(Read.floor(Prompt), Prompt);
        assert_eq!(Prompt.floor(Deny), Deny);
        assert_eq!(Write.floor(Deny), Deny);
        assert_eq!(Read.floor(Read), Read);
    }

    #[test]
    fn file_policy_no_override_inherits_global_wholesale() {
        let global = FilePolicy {
            enabled: true,
            default_tier: FileAccessTier::Deny,
            rules: vec![frule("/data", FileAccessTier::Read)],
            floor: None,
        };
        let eff = FilePolicy::resolve_under_floor(&global, None);
        assert_eq!(eff, global);
    }

    // -- exec_policy resolution (global safe_bins / per-agent trusted_commands)

    fn exec_global() -> ExecPolicy {
        ExecPolicy {
            mode: ExecSecurityMode::Allowlist,
            safe_bins: ["ls", "grep", "rg", "jq", "ps", "stat", "diff"]
                .into_iter()
                .map(String::from)
                .collect(),
            allowed_commands: vec!["docker".to_string()],
            ..ExecPolicy::default()
        }
    }

    /// The blocker this change exists for: a manifest that declares
    /// `[exec_policy]` to set `mode` and nothing else must keep the global
    /// bins, not silently drop to the hardcoded `Default` list.
    #[test]
    fn exec_policy_mode_only_override_keeps_global_safe_bins() {
        let global = exec_global();
        // What `exec_policy_lenient` yields for `[exec_policy] mode = "deny"`:
        // unspecified lists are empty, not `Default`-populated.
        let ov = ExecPolicy {
            mode: ExecSecurityMode::Deny,
            safe_bins: Vec::new(),
            allowed_commands: Vec::new(),
            trusted_commands: Vec::new(),
            shell_env_passthrough: Vec::new(),
            ..ExecPolicy::default()
        };
        let eff = ExecPolicy::resolve_over_global(&global, Some(ov));
        assert_eq!(eff.mode, ExecSecurityMode::Deny, "mode is a hard override");
        assert_eq!(eff.safe_bins, global.safe_bins, "safe_bins inherited");
        assert_eq!(eff.allowed_commands, global.allowed_commands);
    }

    #[test]
    fn exec_policy_nonempty_override_lists_replace_global() {
        let global = exec_global();
        let ov = ExecPolicy {
            safe_bins: vec!["cat".to_string()],
            allowed_commands: vec!["rm".to_string()],
            ..ExecPolicy::default()
        };
        let eff = ExecPolicy::resolve_over_global(&global, Some(ov));
        assert_eq!(eff.safe_bins, vec!["cat".to_string()]);
        assert_eq!(eff.allowed_commands, vec!["rm".to_string()]);
    }

    #[test]
    fn exec_policy_trusted_commands_are_agent_only() {
        let global = ExecPolicy {
            trusted_commands: vec!["git".to_string()],
            ..exec_global()
        };
        // No override: the global's misplaced trusted_commands are dropped.
        let eff = ExecPolicy::resolve_over_global(&global, None);
        assert!(eff.trusted_commands.is_empty());
        assert_eq!(eff.safe_bins, global.safe_bins);
        assert!(global.declares_misplaced_trusted_commands());

        // With an override: the agent's list stands alone, never unioned.
        let ov = ExecPolicy {
            trusted_commands: vec!["cargo".to_string()],
            ..ExecPolicy::default()
        };
        let eff = ExecPolicy::resolve_over_global(&global, Some(ov));
        assert_eq!(eff.trusted_commands, vec!["cargo".to_string()]);
    }

    #[test]
    fn exec_policy_trusted_invocations_are_agent_only() {
        let global = ExecPolicy {
            trusted_invocations: vec!["npx wrangler deploy".to_string()],
            ..exec_global()
        };
        let eff = ExecPolicy::resolve_over_global(&global, None);
        assert!(eff.trusted_invocations.is_empty());
        assert!(global.declares_misplaced_trusted_commands());

        let ov = ExecPolicy {
            trusted_invocations: vec!["npx wrangler deployments".to_string()],
            ..ExecPolicy::default()
        };
        let eff = ExecPolicy::resolve_over_global(&global, Some(ov));
        assert_eq!(
            eff.trusted_invocations,
            vec!["npx wrangler deployments".to_string()]
        );
    }

    #[test]
    fn exec_policy_no_override_is_global_wholesale() {
        let global = exec_global();
        assert_eq!(ExecPolicy::resolve_over_global(&global, None), global);
    }

    #[test]
    fn file_policy_override_cannot_widen_past_global() {
        let root = std::path::Path::new("/ws");
        let global = FilePolicy {
            enabled: true,
            default_tier: FileAccessTier::Deny,
            rules: vec![frule("/data", FileAccessTier::Read)],
            floor: None,
        };
        // Agent tries to widen /data to Write and open /secret (global-denied).
        let ov = FilePolicy {
            enabled: true,
            default_tier: FileAccessTier::Write,
            rules: vec![
                frule("/data", FileAccessTier::Write),
                frule("/secret", FileAccessTier::Write),
            ],
            floor: None,
        };
        let eff = FilePolicy::resolve_under_floor(&global, Some(ov));
        // /data: global Read caps the agent's Write.
        assert_eq!(
            eff.tier_for(std::path::Path::new("/data/x"), root),
            FileAccessTier::Read
        );
        // /secret: global default Deny caps the agent's Write.
        assert_eq!(
            eff.tier_for(std::path::Path::new("/secret/x"), root),
            FileAccessTier::Deny
        );
    }

    #[test]
    fn file_policy_override_may_narrow() {
        let root = std::path::Path::new("/ws");
        let global = FilePolicy {
            enabled: true,
            default_tier: FileAccessTier::Write,
            rules: vec![],
            floor: None,
        };
        let ov = FilePolicy {
            enabled: true,
            default_tier: FileAccessTier::Read,
            rules: vec![frule("/secret", FileAccessTier::Deny)],
            floor: None,
        };
        let eff = FilePolicy::resolve_under_floor(&global, Some(ov));
        assert_eq!(
            eff.tier_for(std::path::Path::new("/x"), root),
            FileAccessTier::Read
        );
        assert_eq!(
            eff.tier_for(std::path::Path::new("/secret/y"), root),
            FileAccessTier::Deny
        );
    }

    #[test]
    fn file_policy_disabled_override_cannot_escape_enabled_floor() {
        let root = std::path::Path::new("/ws");
        let global = FilePolicy {
            enabled: true,
            default_tier: FileAccessTier::Read,
            rules: vec![],
            floor: None,
        };
        // A disabled override must NOT drop back to the legacy clamp when an
        // enabled global floor exists.
        let ov = FilePolicy {
            enabled: false,
            default_tier: FileAccessTier::Write,
            rules: vec![],
            floor: None,
        };
        let eff = FilePolicy::resolve_under_floor(&global, Some(ov));
        assert!(
            eff.is_active(),
            "enabled global floor must force enforcement"
        );
        assert_eq!(
            eff.tier_for(std::path::Path::new("/anything"), root),
            FileAccessTier::Read
        );
    }

    #[test]
    fn file_policy_disabled_global_imposes_no_floor() {
        let root = std::path::Path::new("/ws");
        let global = FilePolicy::default(); // enabled = false
        let ov = FilePolicy {
            enabled: true,
            default_tier: FileAccessTier::Write,
            rules: vec![],
            floor: None,
        };
        let eff = FilePolicy::resolve_under_floor(&global, Some(ov.clone()));
        // Disabled floor is dropped; the override stands unmodified.
        assert_eq!(eff, ov);
        assert_eq!(
            eff.tier_for(std::path::Path::new("/x"), root),
            FileAccessTier::Write
        );
    }

    // ---- tilde-path expansion (Option B: normalize at load time) ----

    #[test]
    fn expand_tilde_leading_slash_form() {
        assert_eq!(
            expand_tilde_with("~/work/proj", Some(PathBuf::from("/home/ben"))),
            "/home/ben/work/proj"
        );
    }

    #[test]
    fn expand_tilde_bare_tilde() {
        assert_eq!(
            expand_tilde_with("~", Some(PathBuf::from("/home/ben"))),
            "/home/ben"
        );
    }

    #[test]
    fn expand_tilde_trailing_slash_home_no_double_sep() {
        // PathBuf::join normalizes the separator regardless of a trailing slash.
        assert_eq!(
            expand_tilde_with("~/x", Some(PathBuf::from("/home/ben/"))),
            "/home/ben/x"
        );
    }

    #[test]
    fn expand_tilde_user_form_left_literal() {
        // No shell-style `~user` lookup: only a leading `~` or `~/` is special.
        assert_eq!(
            expand_tilde_with("~secret/x", Some(PathBuf::from("/home/ben"))),
            "~secret/x"
        );
    }

    #[test]
    fn expand_tilde_absolute_and_relative_unchanged() {
        let home = Some(PathBuf::from("/home/ben"));
        assert_eq!(expand_tilde_with("/abs/path", home.clone()), "/abs/path");
        assert_eq!(expand_tilde_with("rel/path", home), "rel/path");
    }

    #[test]
    fn expand_tilde_no_home_passthrough() {
        // Fail-safe: when home can't be resolved the path is left untouched
        // (it simply won't match — never silently widens).
        assert_eq!(expand_tilde_with("~/foo", None), "~/foo");
    }

    #[test]
    fn file_rule_tilde_expands_on_deserialize() {
        let rule: FileRule = toml::from_str("path = \"~/work\"\ntier = \"write\"").unwrap();
        if let Some(home) = dirs::home_dir() {
            assert_eq!(rule.path, home.join("work").to_string_lossy());
            assert!(std::path::Path::new(&rule.path).is_absolute());
        }
        assert_eq!(rule.tier, FileAccessTier::Write);
    }

    #[test]
    fn tilde_rule_matches_target_after_expansion() {
        // The regression: under `default_tier = deny`, a `~/grant` write rule
        // must actually grant write to a canonical path under $HOME/grant.
        let Some(home) = dirs::home_dir() else {
            return; // no home in this env; nothing to prove
        };
        let fp: FilePolicy = toml::from_str(
            "enabled = true\ndefault_tier = \"deny\"\n[[rules]]\npath = \"~/grant\"\ntier = \"write\"\n",
        )
        .unwrap();
        let target = home.join("grant").join("file.txt");
        let ws = std::path::Path::new("/some/other/workspace");
        assert_eq!(fp.tier_for(&target, ws), FileAccessTier::Write);
        // A sibling outside the grant still hits the deny default.
        let ungranted = home.join("ungranted").join("file.txt");
        assert_eq!(fp.tier_for(&ungranted, ws), FileAccessTier::Deny);
    }

    #[test]
    fn web_fetch_default_max_bytes_is_raised() {
        // Guards the default bump: agents routinely fetch logs/docs, so the
        // floor is 250k bytes, not the old 50k.
        assert_eq!(WebFetchConfig::default().max_bytes, 250_000);
    }

    #[test]
    fn web_fetch_accepts_legacy_max_chars_key() {
        // Backward-compat: configs written against the old field name must
        // keep deserializing into `max_bytes` via the serde alias — else a
        // bare rename silently drops users back to the default (the very
        // bug this rename fixes).
        let cfg: WebFetchConfig = toml::from_str("max_chars = 123456").unwrap();
        assert_eq!(cfg.max_bytes, 123_456);
    }

    #[test]
    fn web_fetch_accepts_new_max_bytes_key() {
        let cfg: WebFetchConfig = toml::from_str("max_bytes = 654321").unwrap();
        assert_eq!(cfg.max_bytes, 654_321);
    }

    #[test]
    fn operator_alerts_parses_and_targets() {
        let cfg: KernelConfig = toml::from_str(
            "[operator_alerts]\nchannel = \"discord\"\nrecipient = \"1476626559401066688\"\n",
        )
        .unwrap();
        assert_eq!(
            cfg.operator_alerts.target(),
            Some(("discord", "1476626559401066688"))
        );
    }

    #[test]
    fn operator_alerts_off_unless_both_set() {
        assert_eq!(KernelConfig::default().operator_alerts.target(), None);
        for (c, r) in [("discord", ""), ("", "123"), ("  ", "123")] {
            let oa = OperatorAlertsConfig {
                channel: c.into(),
                recipient: r.into(),
            };
            assert_eq!(oa.target(), None, "{c:?}/{r:?}");
        }
    }
}
