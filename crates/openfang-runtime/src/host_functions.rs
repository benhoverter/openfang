//! Host function implementations for the WASM sandbox.
//!
//! Each function checks capabilities before executing. Deny-by-default:
//! if no matching capability is found, the operation is rejected.
//!
//! These functions are called from the `host_call` dispatch in `sandbox.rs`.
//! They receive `&GuestState` (not `&mut`) and return JSON values.

use crate::sandbox::GuestState;
use crate::web_fetch;
use openfang_types::capability::{capability_matches, Capability};
use serde_json::json;
use std::path::{Component, Path};
use tracing::debug;

/// Dispatch a host call to the appropriate handler.
///
/// Returns JSON: `{"ok": ...}` on success, `{"error": "..."}` on failure.
pub fn dispatch(state: &GuestState, method: &str, params: &serde_json::Value) -> serde_json::Value {
    debug!(method, "WASM host_call dispatch");
    match method {
        // Always allowed (no capability check)
        "time_now" => host_time_now(),

        // Filesystem — requires FileRead/FileWrite
        "fs_read" => host_fs_read(state, params),
        "fs_write" => host_fs_write(state, params),
        "fs_list" => host_fs_list(state, params),

        // Network — requires NetConnect
        "net_fetch" => host_net_fetch(state, params),

        // Shell — requires ShellExec
        "shell_exec" => host_shell_exec(state, params),

        // Environment — requires EnvRead
        "env_read" => host_env_read(state, params),

        // Memory KV — requires MemoryRead/MemoryWrite
        "kv_get" => host_kv_get(state, params),
        "kv_set" => host_kv_set(state, params),

        // Agent interaction — requires AgentMessage/AgentSpawn
        "agent_send" => host_agent_send(state, params),
        "agent_spawn" => host_agent_spawn(state, params),

        _ => json!({"error": format!("Unknown host method: {method}")}),
    }
}

// ---------------------------------------------------------------------------
// Capability checking
// ---------------------------------------------------------------------------

/// Check that the guest has a capability matching `required`.
/// Returns `Ok(())` if granted, `Err(json)` with an error response if denied.
fn check_capability(
    capabilities: &[Capability],
    required: &Capability,
) -> Result<(), serde_json::Value> {
    for granted in capabilities {
        if capability_matches(granted, required) {
            return Ok(());
        }
    }
    Err(json!({"error": format!("Capability denied: {required:?}")}))
}

// ---------------------------------------------------------------------------
// Path traversal protection
// ---------------------------------------------------------------------------

/// Secure path resolution — NEVER returns raw unchecked paths.
/// Rejects traversal components, resolves symlinks where possible.
fn safe_resolve_path(path: &str) -> Result<std::path::PathBuf, serde_json::Value> {
    let p = Path::new(path);

    // Phase 1: Reject any path with ".." components (even if they'd resolve safely)
    for component in p.components() {
        if matches!(component, Component::ParentDir) {
            return Err(json!({"error": "Path traversal denied: '..' components forbidden"}));
        }
    }

    // Phase 2: Canonicalize to resolve symlinks and normalize
    std::fs::canonicalize(p).map_err(|e| json!({"error": format!("Cannot resolve path: {e}")}))
}

/// For writes where the file may not exist yet: canonicalize the parent, validate the filename.
fn safe_resolve_parent(path: &str) -> Result<std::path::PathBuf, serde_json::Value> {
    let p = Path::new(path);

    for component in p.components() {
        if matches!(component, Component::ParentDir) {
            return Err(json!({"error": "Path traversal denied: '..' components forbidden"}));
        }
    }

    let parent = p
        .parent()
        .filter(|par| !par.as_os_str().is_empty())
        .ok_or_else(|| json!({"error": "Invalid path: no parent directory"}))?;

    let canonical_parent = std::fs::canonicalize(parent)
        .map_err(|e| json!({"error": format!("Cannot resolve parent directory: {e}")}))?;

    let file_name = p
        .file_name()
        .ok_or_else(|| json!({"error": "Invalid path: no file name"}))?;

    // Double-check filename doesn't contain traversal (belt-and-suspenders)
    if file_name.to_string_lossy().contains("..") {
        return Err(json!({"error": "Path traversal denied in file name"}));
    }

    Ok(canonical_parent.join(file_name))
}

/// Run the sandbox floor on an already-canonical read path, then check the
/// FileRead grant against that real path too. The grant was matched on the
/// raw path; a symlink under a granted prefix must not carry the read past it.
fn floor_read(
    state: &GuestState,
    canonical: std::path::PathBuf,
) -> Result<std::path::PathBuf, serde_json::Value> {
    let real = canonical
        .to_str()
        .ok_or_else(|| "Invalid path: not UTF-8".to_string())
        .and_then(|p| crate::workspace_sandbox::sandbox_floor(p, Path::new("/")))
        .map_err(|e| json!({"error": e}))?;
    check_capability(
        &state.capabilities,
        &Capability::FileRead(real.to_string_lossy().into_owned()),
    )?;
    Ok(real)
}

// ---------------------------------------------------------------------------
// SSRF protection — delegates to the canonical implementation in web_fetch.rs
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Always-allowed functions
// ---------------------------------------------------------------------------

fn host_time_now() -> serde_json::Value {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    json!({"ok": now})
}

// ---------------------------------------------------------------------------
// Filesystem (capability-checked)
// ---------------------------------------------------------------------------

fn host_fs_read(state: &GuestState, params: &serde_json::Value) -> serde_json::Value {
    let path = match params.get("path").and_then(|p| p.as_str()) {
        Some(p) => p,
        None => return json!({"error": "Missing 'path' parameter"}),
    };
    // Check capability with raw path first
    if let Err(e) = check_capability(&state.capabilities, &Capability::FileRead(path.to_string())) {
        return e;
    }
    // SECURITY: Reject path traversal after capability gate
    let canonical = match safe_resolve_path(path) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let canonical = match floor_read(state, canonical) {
        Ok(c) => c,
        Err(e) => return e,
    };
    match std::fs::read_to_string(&canonical) {
        Ok(content) => json!({"ok": content}),
        Err(e) => json!({"error": format!("fs_read failed: {e}")}),
    }
}

fn host_fs_write(state: &GuestState, params: &serde_json::Value) -> serde_json::Value {
    let path = match params.get("path").and_then(|p| p.as_str()) {
        Some(p) => p,
        None => return json!({"error": "Missing 'path' parameter"}),
    };
    let content = match params.get("content").and_then(|c| c.as_str()) {
        Some(c) => c,
        None => return json!({"error": "Missing 'content' parameter"}),
    };
    // Check capability with raw path first
    if let Err(e) = check_capability(
        &state.capabilities,
        &Capability::FileWrite(path.to_string()),
    ) {
        return e;
    }
    // SECURITY: Reject path traversal after capability gate
    let write_path = match safe_resolve_parent(path) {
        Ok(p) => p,
        Err(e) => return e,
    };
    // SECURITY: the same floor the file tools run. A broad FileWrite glob must
    // not reach agent manifests, RULES.md, config.toml or other protected
    // paths. Write to the path it returns: it follows an existing symlink at
    // the final component, which safe_resolve_parent does not.
    let write_path = match write_path
        .to_str()
        .ok_or_else(|| "Invalid path: not UTF-8".to_string())
        .and_then(|p| crate::workspace_sandbox::write_floor(p, Path::new("/")))
    {
        Ok(p) => p,
        Err(e) => return json!({"error": e}),
    };
    // The grant was matched on the raw path; check it against the real one
    // too, so a link under a granted prefix cannot carry the write past it.
    if let Err(e) = check_capability(
        &state.capabilities,
        &Capability::FileWrite(write_path.to_string_lossy().into_owned()),
    ) {
        return e;
    }
    match crate::workspace_sandbox::write_no_follow(&write_path, content.as_bytes()) {
        Ok(()) => json!({"ok": true}),
        Err(e) => json!({"error": format!("fs_write failed: {e}")}),
    }
}

fn host_fs_list(state: &GuestState, params: &serde_json::Value) -> serde_json::Value {
    let path = match params.get("path").and_then(|p| p.as_str()) {
        Some(p) => p,
        None => return json!({"error": "Missing 'path' parameter"}),
    };
    // Check capability with raw path first
    if let Err(e) = check_capability(&state.capabilities, &Capability::FileRead(path.to_string())) {
        return e;
    }
    // SECURITY: Reject path traversal after capability gate
    let canonical = match safe_resolve_path(path) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let canonical = match floor_read(state, canonical) {
        Ok(c) => c,
        Err(e) => return e,
    };
    match std::fs::read_dir(&canonical) {
        Ok(entries) => {
            let names: Vec<String> = entries
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().to_string())
                .collect();
            json!({"ok": names})
        }
        Err(e) => json!({"error": format!("fs_list failed: {e}")}),
    }
}

// ---------------------------------------------------------------------------
// Network (capability-checked)
// ---------------------------------------------------------------------------

fn host_net_fetch(state: &GuestState, params: &serde_json::Value) -> serde_json::Value {
    let url = match params.get("url").and_then(|u| u.as_str()) {
        Some(u) => u,
        None => return json!({"error": "Missing 'url' parameter"}),
    };
    let method = params
        .get("method")
        .and_then(|m| m.as_str())
        .unwrap_or("GET");
    let body = params.get("body").and_then(|b| b.as_str()).unwrap_or("");

    // SECURITY: SSRF protection — delegates to the canonical check in web_fetch
    // which includes the full blocklist, metadata IP detection, IPv6 support,
    // and respects the ssrf_allowed_hosts configuration.
    if let Err(msg) = web_fetch::check_ssrf(url, &state.ssrf_allowed_hosts) {
        return json!({"error": msg});
    }

    // Extract host:port from URL for capability check
    let host = web_fetch::extract_host(url);
    if let Err(e) = check_capability(&state.capabilities, &Capability::NetConnect(host)) {
        return e;
    }

    state.tokio_handle.block_on(async {
        let client = reqwest::Client::new();
        let request = match method.to_uppercase().as_str() {
            "POST" => client.post(url).body(body.to_string()),
            "PUT" => client.put(url).body(body.to_string()),
            "DELETE" => client.delete(url),
            _ => client.get(url),
        };
        match request.send().await {
            Ok(resp) => {
                let status = resp.status().as_u16();
                match resp.text().await {
                    Ok(text) => json!({"ok": {"status": status, "body": text}}),
                    Err(e) => json!({"error": format!("Failed to read response: {e}")}),
                }
            }
            Err(e) => json!({"error": format!("Request failed: {e}")}),
        }
    })
}

// ---------------------------------------------------------------------------
// Shell (capability-checked)
// ---------------------------------------------------------------------------

fn host_shell_exec(state: &GuestState, params: &serde_json::Value) -> serde_json::Value {
    let command = match params.get("command").and_then(|c| c.as_str()) {
        Some(c) => c,
        None => return json!({"error": "Missing 'command' parameter"}),
    };
    if let Err(e) = check_capability(
        &state.capabilities,
        &Capability::ShellExec(command.to_string()),
    ) {
        return e;
    }

    let args: Vec<&str> = params
        .get("args")
        .and_then(|a| a.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();

    // Command::new does NOT use a shell — safe from shell injection.
    // Each argument is passed directly to the process.
    match std::process::Command::new(command).args(&args).output() {
        Ok(output) => {
            let stdout = String::from_utf8_lossy(&output.stdout).to_string();
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            json!({
                "ok": {
                    "exit_code": output.status.code(),
                    "stdout": stdout,
                    "stderr": stderr,
                }
            })
        }
        Err(e) => json!({"error": format!("shell_exec failed: {e}")}),
    }
}

// ---------------------------------------------------------------------------
// Environment (capability-checked)
// ---------------------------------------------------------------------------

fn host_env_read(state: &GuestState, params: &serde_json::Value) -> serde_json::Value {
    let name = match params.get("name").and_then(|n| n.as_str()) {
        Some(n) => n,
        None => return json!({"error": "Missing 'name' parameter"}),
    };
    if let Err(e) = check_capability(&state.capabilities, &Capability::EnvRead(name.to_string())) {
        return e;
    }
    match std::env::var(name) {
        Ok(val) => json!({"ok": val}),
        Err(_) => json!({"ok": null}),
    }
}

// ---------------------------------------------------------------------------
// Memory KV (capability-checked, uses kernel handle)
// ---------------------------------------------------------------------------

fn host_kv_get(state: &GuestState, params: &serde_json::Value) -> serde_json::Value {
    let key = match params.get("key").and_then(|k| k.as_str()) {
        Some(k) => k,
        None => return json!({"error": "Missing 'key' parameter"}),
    };
    if let Err(e) = check_capability(
        &state.capabilities,
        &Capability::MemoryRead(key.to_string()),
    ) {
        return e;
    }
    let kernel = match &state.kernel {
        Some(k) => k,
        None => return json!({"error": "No kernel handle available"}),
    };
    // ANAI-165: the guest's own agent id is already in `GuestState` and has
    // been capability-checked above, so scoping this path is free.
    match kernel.memory_recall(Some(&state.agent_id), key) {
        Ok(Some(val)) => json!({"ok": val}),
        Ok(None) => json!({"ok": null}),
        Err(e) => json!({"error": e}),
    }
}

fn host_kv_set(state: &GuestState, params: &serde_json::Value) -> serde_json::Value {
    let key = match params.get("key").and_then(|k| k.as_str()) {
        Some(k) => k,
        None => return json!({"error": "Missing 'key' parameter"}),
    };
    let value = match params.get("value") {
        Some(v) => v.clone(),
        None => return json!({"error": "Missing 'value' parameter"}),
    };
    if let Err(e) = check_capability(
        &state.capabilities,
        &Capability::MemoryWrite(key.to_string()),
    ) {
        return e;
    }
    let kernel = match &state.kernel {
        Some(k) => k,
        None => return json!({"error": "No kernel handle available"}),
    };
    match kernel.memory_store(Some(&state.agent_id), key, value) {
        Ok(()) => json!({"ok": true}),
        Err(e) => json!({"error": e}),
    }
}

// ---------------------------------------------------------------------------
// Agent interaction (capability-checked, uses kernel handle)
// ---------------------------------------------------------------------------

fn host_agent_send(state: &GuestState, params: &serde_json::Value) -> serde_json::Value {
    let target = match params.get("target").and_then(|t| t.as_str()) {
        Some(t) => t,
        None => return json!({"error": "Missing 'target' parameter"}),
    };
    let message = match params.get("message").and_then(|m| m.as_str()) {
        Some(m) => m,
        None => return json!({"error": "Missing 'message' parameter"}),
    };
    if let Err(e) = check_capability(
        &state.capabilities,
        &Capability::AgentMessage(target.to_string()),
    ) {
        return e;
    }
    let kernel = match &state.kernel {
        Some(k) => k,
        None => return json!({"error": "No kernel handle available"}),
    };
    match state
        .tokio_handle
        .block_on(kernel.send_to_agent(target, message))
    {
        Ok(response) => json!({"ok": response}),
        Err(e) => json!({"error": e}),
    }
}

fn host_agent_spawn(state: &GuestState, params: &serde_json::Value) -> serde_json::Value {
    if let Err(e) = check_capability(&state.capabilities, &Capability::AgentSpawn) {
        return e;
    }
    let manifest_toml = match params.get("manifest").and_then(|m| m.as_str()) {
        Some(m) => m,
        None => return json!({"error": "Missing 'manifest' parameter"}),
    };
    let kernel = match &state.kernel {
        Some(k) => k,
        None => return json!({"error": "No kernel handle available"}),
    };
    // SECURITY: Enforce capability inheritance — child <= parent
    match state.tokio_handle.block_on(kernel.spawn_agent_checked(
        manifest_toml,
        Some(&state.agent_id),
        &state.capabilities,
    )) {
        Ok((id, name)) => json!({"ok": {"id": id, "name": name}}),
        Err(e) => json!({"error": e}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state(capabilities: Vec<Capability>) -> GuestState {
        GuestState {
            capabilities,
            kernel: None,
            agent_id: "test-agent".to_string(),
            tokio_handle: tokio::runtime::Handle::current(),
            ssrf_allowed_hosts: Vec::new(),
        }
    }

    #[tokio::test]
    async fn test_time_now_always_allowed() {
        let result = host_time_now();
        assert!(result.get("ok").is_some());
        let ts = result["ok"].as_u64().unwrap();
        assert!(ts > 1_700_000_000);
    }

    #[tokio::test]
    async fn test_fs_read_denied_no_capability() {
        let state = test_state(vec![]);
        let result = host_fs_read(&state, &json!({"path": "/etc/passwd"}));
        let err = result["error"].as_str().unwrap();
        assert!(err.contains("denied"));
    }

    #[tokio::test]
    async fn test_fs_write_denied_no_capability() {
        let state = test_state(vec![]);
        let result = host_fs_write(&state, &json!({"path": "/tmp/test", "content": "hello"}));
        let err = result["error"].as_str().unwrap();
        assert!(err.contains("denied"));
    }

    #[tokio::test]
    async fn test_fs_read_granted_wildcard() {
        let state = test_state(vec![Capability::FileRead("*".to_string())]);
        let result = host_fs_read(&state, &json!({"path": "Cargo.toml"}));
        // Should not be capability-denied (may still fail on path)
        if let Some(err) = result.get("error") {
            let msg = err.as_str().unwrap_or("");
            assert!(
                !msg.contains("denied"),
                "Should not be capability-denied: {msg}"
            );
        }
    }

    #[tokio::test]
    async fn test_shell_exec_denied() {
        let state = test_state(vec![]);
        let result = host_shell_exec(&state, &json!({"command": "ls"}));
        let err = result["error"].as_str().unwrap();
        assert!(err.contains("denied"));
    }

    #[tokio::test]
    async fn test_env_read_denied() {
        let state = test_state(vec![]);
        let result = host_env_read(&state, &json!({"name": "HOME"}));
        let err = result["error"].as_str().unwrap();
        assert!(err.contains("denied"));
    }

    #[tokio::test]
    async fn test_env_read_granted() {
        let state = test_state(vec![Capability::EnvRead("PATH".to_string())]);
        let result = host_env_read(&state, &json!({"name": "PATH"}));
        assert!(result.get("ok").is_some(), "Expected ok: {:?}", result);
    }

    #[tokio::test]
    async fn test_kv_get_no_kernel() {
        let state = test_state(vec![Capability::MemoryRead("*".to_string())]);
        let result = host_kv_get(&state, &json!({"key": "test"}));
        let err = result["error"].as_str().unwrap();
        assert!(err.contains("kernel"));
    }

    #[tokio::test]
    async fn test_agent_send_denied() {
        let state = test_state(vec![]);
        let result = host_agent_send(&state, &json!({"target": "some-agent", "message": "hello"}));
        let err = result["error"].as_str().unwrap();
        assert!(err.contains("denied"));
    }

    #[tokio::test]
    async fn test_agent_spawn_denied() {
        let state = test_state(vec![]);
        let result = host_agent_spawn(&state, &json!({"manifest": "name = 'test'"}));
        let err = result["error"].as_str().unwrap();
        assert!(err.contains("denied"));
    }

    #[tokio::test]
    async fn test_dispatch_unknown_method() {
        let state = test_state(vec![]);
        let result = dispatch(&state, "bogus_method", &json!({}));
        let err = result["error"].as_str().unwrap();
        assert!(err.contains("Unknown"));
    }

    #[tokio::test]
    async fn test_missing_params() {
        let state = test_state(vec![Capability::FileRead("*".to_string())]);
        let result = host_fs_read(&state, &json!({}));
        let err = result["error"].as_str().unwrap();
        assert!(err.contains("Missing"));
    }

    #[test]
    fn test_safe_resolve_path_traversal() {
        assert!(safe_resolve_path("../etc/passwd").is_err());
        assert!(safe_resolve_path("/tmp/../../etc/passwd").is_err());
        assert!(safe_resolve_path("foo/../bar").is_err());
    }

    #[test]
    fn test_safe_resolve_parent_traversal() {
        assert!(safe_resolve_parent("../malicious.txt").is_err());
        assert!(safe_resolve_parent("/tmp/../../etc/shadow").is_err());
    }

    // WASM fs_write runs the file tools' write floor, so a broad FileWrite
    // glob cannot reach protected OpenFang paths.

    fn write_at(path: &std::path::Path) -> serde_json::Value {
        let state = test_state(vec![Capability::FileWrite("*".to_string())]);
        host_fs_write(
            &state,
            &json!({"path": path.to_str().unwrap(), "content": "x"}),
        )
    }

    #[tokio::test]
    async fn test_fs_write_denies_agent_manifest() {
        let h = crate::workspace_sandbox::tests::FakeHome::new();
        let dir = h.path.join("agents").join("a");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("agent.toml"), "orig").unwrap();
        let r = write_at(&dir.join("agent.toml"));
        assert!(r["error"].as_str().unwrap().contains("agent-config"), "{r}");
        assert_eq!(
            std::fs::read_to_string(dir.join("agent.toml")).unwrap(),
            "orig"
        );
        // Creating a new file under agents/ is refused too.
        let r = write_at(&dir.join("agent.toml.bak"));
        assert!(r["error"].as_str().unwrap().contains("agent-config"), "{r}");
        assert!(!dir.join("agent.toml.bak").exists());
    }

    #[tokio::test]
    async fn test_fs_write_denies_rules_md() {
        let h = crate::workspace_sandbox::tests::FakeHome::new();
        std::fs::write(h.path.join("RULES.md"), "orig").unwrap();
        let r = write_at(&h.path.join("RULES.md"));
        assert!(r["error"].as_str().unwrap().contains("fleet-rules"), "{r}");
        assert_eq!(
            std::fs::read_to_string(h.path.join("RULES.md")).unwrap(),
            "orig"
        );
    }

    #[tokio::test]
    async fn test_fs_write_denies_sensitive_path() {
        let h = crate::workspace_sandbox::tests::FakeHome::new();
        let r = write_at(&h.path.join("secrets.env"));
        assert!(r["error"].as_str().unwrap().contains("secrets"), "{r}");
        assert!(!h.path.join("secrets.env").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_fs_write_denies_symlink_to_manifest() {
        let h = crate::workspace_sandbox::tests::FakeHome::new();
        let dir = h.path.join("agents").join("a");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("agent.toml"), "orig").unwrap();
        let ws = h.path.join("workspaces").join("a");
        std::fs::create_dir_all(&ws).unwrap();
        std::os::unix::fs::symlink(dir.join("agent.toml"), ws.join("link.toml")).unwrap();
        let r = write_at(&ws.join("link.toml"));
        assert!(r["error"].as_str().unwrap().contains("agent-config"), "{r}");
        assert_eq!(
            std::fs::read_to_string(dir.join("agent.toml")).unwrap(),
            "orig"
        );
    }

    #[tokio::test]
    async fn test_fs_write_allows_workspace_file() {
        let h = crate::workspace_sandbox::tests::FakeHome::new();
        let ws = h.path.join("workspaces").join("a");
        std::fs::create_dir_all(&ws).unwrap();
        let r = write_at(&ws.join("out.txt"));
        assert_eq!(r["ok"], json!(true), "{r}");
        assert_eq!(std::fs::read_to_string(ws.join("out.txt")).unwrap(), "x");
    }

    // A grant matched on the raw path must also match the real path.
    #[cfg(unix)]
    #[tokio::test]
    async fn test_fs_write_grant_checked_on_real_path() {
        let h = crate::workspace_sandbox::tests::FakeHome::new();
        let ws = h.path.join("workspaces").join("a");
        let other = h.path.join("workspaces").join("b");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        std::fs::write(other.join("t.txt"), "orig").unwrap();
        std::os::unix::fs::symlink(other.join("t.txt"), ws.join("link.txt")).unwrap();
        let ws_c = ws.canonicalize().unwrap();
        let state = test_state(vec![Capability::FileWrite(format!("{}/*", ws_c.display()))]);
        let r = host_fs_write(
            &state,
            &json!({"path": ws_c.join("link.txt").to_str().unwrap(), "content": "x"}),
        );
        assert!(r["error"].as_str().unwrap().contains("denied"), "{r}");
        assert_eq!(
            std::fs::read_to_string(other.join("t.txt")).unwrap(),
            "orig"
        );
    }

    // A dangling link must not let a write create its target.
    #[cfg(unix)]
    #[tokio::test]
    async fn test_fs_write_refuses_dangling_link() {
        let h = crate::workspace_sandbox::tests::FakeHome::new();
        let agent = h.path.join("agents").join("a");
        std::fs::create_dir_all(&agent).unwrap();
        let ws = h.path.join("workspaces").join("a");
        std::fs::create_dir_all(&ws).unwrap();
        std::os::unix::fs::symlink(agent.join("new.toml"), ws.join("out.toml")).unwrap();
        let r = write_at(&ws.join("out.toml"));
        assert!(r["error"].as_str().unwrap().contains("symlink"), "{r}");
        assert!(!agent.join("new.toml").exists());
    }

    fn read_state() -> GuestState {
        test_state(vec![Capability::FileRead("*".to_string())])
    }

    #[tokio::test]
    async fn test_fs_read_denies_sensitive_paths() {
        let h = crate::workspace_sandbox::tests::FakeHome::new();
        std::fs::write(h.path.join("config.toml"), "k = 1").unwrap();
        std::fs::write(h.path.join("secrets.env"), "KEY=x").unwrap();
        for name in ["config.toml", "secrets.env"] {
            let p = h.path.join(name);
            let r = host_fs_read(&read_state(), &json!({"path": p.to_str().unwrap()}));
            assert!(
                r["error"].as_str().unwrap().contains("denied"),
                "{name}: {r}"
            );
        }
    }

    #[tokio::test]
    async fn test_fs_list_denies_sensitive_dir() {
        let h = crate::workspace_sandbox::tests::FakeHome::new();
        std::fs::create_dir_all(h.path.join("vault")).unwrap();
        let p = h.path.join("vault");
        let r = host_fs_list(&read_state(), &json!({"path": p.to_str().unwrap()}));
        assert!(r["error"].as_str().unwrap().contains("denied"), "{r}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_fs_read_denies_symlink_to_secrets() {
        let h = crate::workspace_sandbox::tests::FakeHome::new();
        std::fs::write(h.path.join("secrets.env"), "KEY=x").unwrap();
        let ws = h.path.join("workspaces").join("a");
        std::fs::create_dir_all(&ws).unwrap();
        std::os::unix::fs::symlink(h.path.join("secrets.env"), ws.join("s.txt")).unwrap();
        let p = ws.join("s.txt");
        let r = host_fs_read(&read_state(), &json!({"path": p.to_str().unwrap()}));
        assert!(r["error"].as_str().unwrap().contains("denied"), "{r}");
    }

    #[tokio::test]
    async fn test_fs_read_and_list_allow_workspace() {
        let h = crate::workspace_sandbox::tests::FakeHome::new();
        let ws = h.path.join("workspaces").join("a");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("n.txt"), "hi").unwrap();
        let r = host_fs_read(
            &read_state(),
            &json!({"path": ws.join("n.txt").to_str().unwrap()}),
        );
        assert_eq!(r["ok"], json!("hi"), "{r}");
        let r = host_fs_list(&read_state(), &json!({"path": ws.to_str().unwrap()}));
        assert_eq!(r["ok"], json!(["n.txt"]), "{r}");
    }

    // SSRF tests now exercise the canonical implementation in web_fetch.rs,
    // which is the same code path used by host_net_fetch at runtime.
    // This verifies the integration works end-to-end for WASM host calls.

    #[test]
    fn test_ssrf_private_ips_blocked() {
        let no_allow: Vec<String> = vec![];
        assert!(web_fetch::check_ssrf("http://127.0.0.1:8080/secret", &no_allow).is_err());
        assert!(web_fetch::check_ssrf("http://localhost:3000/api", &no_allow).is_err());
        assert!(web_fetch::check_ssrf("http://169.254.169.254/metadata", &no_allow).is_err());
        assert!(
            web_fetch::check_ssrf("http://metadata.google.internal/v1/instance", &no_allow)
                .is_err()
        );
        // These were previously missing from host_functions — now covered:
        assert!(web_fetch::check_ssrf("http://[::1]:8080/secret", &no_allow).is_err());
        assert!(web_fetch::check_ssrf("http://100.100.100.200/metadata", &no_allow).is_err());
    }

    #[test]
    fn test_ssrf_public_ips_allowed() {
        let no_allow: Vec<String> = vec![];
        assert!(web_fetch::check_ssrf("https://api.openai.com/v1/chat", &no_allow).is_ok());
        assert!(web_fetch::check_ssrf("https://google.com", &no_allow).is_ok());
    }

    #[test]
    fn test_ssrf_scheme_validation() {
        let no_allow: Vec<String> = vec![];
        assert!(web_fetch::check_ssrf("file:///etc/passwd", &no_allow).is_err());
        assert!(web_fetch::check_ssrf("gopher://evil.com", &no_allow).is_err());
        assert!(web_fetch::check_ssrf("ftp://example.com", &no_allow).is_err());
    }

    #[test]
    fn test_ssrf_allowlist_respected() {
        let allowed = vec!["192.168.1.0/24".to_string()];
        // Private IP that matches allowlist — should pass
        assert!(web_fetch::check_ssrf("http://192.168.1.100:8080/api", &allowed).is_ok());
        // Private IP outside allowlist — should still block
        let no_allow: Vec<String> = vec![];
        assert!(web_fetch::check_ssrf("http://192.168.1.100:8080/api", &no_allow).is_err());
    }

    #[test]
    fn test_extract_host_delegates_to_web_fetch() {
        assert_eq!(
            web_fetch::extract_host("https://api.openai.com/v1/chat"),
            "api.openai.com:443"
        );
        assert_eq!(
            web_fetch::extract_host("http://localhost:8080/api"),
            "localhost:8080"
        );
        assert_eq!(
            web_fetch::extract_host("http://example.com"),
            "example.com:80"
        );
        // IPv6 — previously not handled by host_functions
        assert_eq!(
            web_fetch::extract_host("http://[::1]:9090/test"),
            "[::1]:9090"
        );
    }
}
