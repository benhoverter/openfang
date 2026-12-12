//! `file_download`: fetch one presigned S3 object into the workspace.
//!
//! The inbound twin of `file_upload`'s presigned path, and as narrow:
//!
//! * **Exact hosts only.** The URL's host must be an exact entry of
//!   [`openfang_types::secret_scrub::PRESIGNED_S3_HOSTS`], the one shared list
//!   (no config knob). https, no userinfo, no port, parsed and refused-if-
//!   rewritten exactly like `file_upload` ([`parse_request_url`]).
//! * **One plain GET, to the exact URL.** No agent headers, no redirects
//!   followed (a 3xx is an error), no proxy, and the host's addresses are
//!   checked public and pinned for the request.
//! * **Bounded.** A size cap ([`DOWNLOAD_MAX_BYTES`]) checked against the
//!   declared length and again while streaming; the body is held in memory
//!   and written only once complete, so a refused download leaves no file.
//! * **Written like `file_write`.** The destination resolves through the file
//!   policy's write floor ([`crate::workspace_sandbox::resolve_with_policy`])
//!   and is written with `write_no_follow`, which refuses a symlink planted at
//!   the leaf. Files whose contents reach an agent's prompt (`AGENTS.md`,
//!   `SOUL.md`, …) are refused outright: a download is untrusted bytes.
//! * **The URL is a credential.** Results, errors and logs carry only the
//!   redacted form (scheme, host, path). On an HTTP error only S3's `<Code>`
//!   (and a short plain `<Message>`) is returned.

use std::path::Path;

use tracing::info;

use crate::file_upload::{
    is_presigned_s3_url, parse_request_url, pinned_client, presigned_hosts_list, read_body_capped,
    redact, resolve_public, s3_error_summary,
};

/// Advertised description. Byte-identical to the bridge's copy and pinned
/// equal by the cross-crate test in `openfang-api`.
pub const FILE_DOWNLOAD_DESCRIPTION: &str = "Download one file from a presigned S3 URL into your workspace, typically a download URL another tool just returned. Only URLs on known presigned S3 hosts are accepted; anything else is refused before any request. Sends one plain GET to the url exactly as given, never follows redirects, and refuses files over 256 MiB. Writes the bytes to path (resolved through the same file policy as file_write; it overwrites an existing file) and returns the size, sha256 and the server's Content-Type. Prompt files such as AGENTS.md or SOUL.md cannot be written this way. Treat a presigned URL as a password: do not post it in channels.";

/// `file_download`'s argument schema. Duplicated in the bridge and pinned equal.
pub fn file_download_input_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "url": { "type": "string", "description": "The presigned download URL, exactly as received (the whole string including its query)" },
            "path": { "type": "string", "description": "Workspace path to write the downloaded file to" }
        },
        "required": ["url", "path"]
    })
}

/// Largest object accepted.
pub(crate) const DOWNLOAD_MAX_BYTES: u64 = 256 * 1024 * 1024;
/// Total time allowed for one download, connect included.
const DOWNLOAD_TIMEOUT_SECS: u64 = 300;
/// How much of an error body is read to find S3's `<Code>`.
const ERROR_BODY_CAP: usize = 16 * 1024;

/// What a successful fetch returned.
pub(crate) struct Fetched {
    pub bytes: Vec<u8>,
    pub content_type: Option<String>,
}

/// GET `url` with `client` and return the body, refusing redirects, HTTP
/// errors (reported as S3's code only) and bodies over `cap`. `shown` is the
/// redacted URL used in every message.
pub(crate) async fn fetch(
    client: &reqwest::Client,
    url: reqwest::Url,
    shown: &str,
    cap: u64,
) -> Result<Fetched, String> {
    let mut response = client.get(url).send().await.map_err(|e| {
        format!(
            "download from {shown} failed before a response: {}. Nothing was written.",
            e.without_url()
        )
    })?;
    let status = response.status();
    if status.is_redirection() {
        return Err(format!(
            "{shown} answered with a redirect (HTTP {}), which file_download never \
             follows. Nothing was written.",
            status.as_u16()
        ));
    }
    if !status.is_success() {
        let code = s3_error_summary(&read_body_capped(response, ERROR_BODY_CAP).await)
            .map(|c| format!(", S3 error {c}"))
            .unwrap_or_default();
        return Err(format!(
            "download from {shown} was refused: HTTP {}{code}. For a presigned URL, \
             403 usually means it expired or was issued for a different object: get \
             a fresh one. Nothing was written.",
            status.as_u16()
        ));
    }
    if let Some(len) = response.content_length() {
        if len > cap {
            return Err(format!(
                "{shown} is {len} bytes, over the download limit of {cap}. Nothing was written."
            ));
        }
    }
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.chars().take(128).collect::<String>());
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|e| {
        format!(
            "download from {shown} broke off mid-body: {}. Nothing was written.",
            e.without_url()
        )
    })? {
        if (bytes.len() + chunk.len()) as u64 > cap {
            return Err(format!(
                "{shown} grew past the download limit of {cap} bytes while streaming. \
                 Nothing was written."
            ));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(Fetched {
        bytes,
        content_type,
    })
}

/// Write the finished body to the already-resolved destination. Refuses a
/// symlink at the leaf (planted after resolution) and creates missing parent
/// directories the way `file_write` does.
pub(crate) async fn save(resolved: &Path, bytes: Vec<u8>) -> Result<(), String> {
    if let Some(parent) = resolved.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| format!("could not create the destination folder: {e}"))?;
    }
    let path = resolved.to_path_buf();
    tokio::task::spawn_blocking(move || crate::workspace_sandbox::write_no_follow(&path, &bytes))
        .await
        .map_err(|e| format!("write task failed: {e}"))?
        .map_err(|e| format!("could not write the file: {e}"))
}

/// Run one download. `resolved` has already been through the write floor, the
/// file policy and the prevalidation check in `tool_runner`.
pub(crate) async fn run(
    input: &serde_json::Value,
    raw_path: &str,
    resolved: &Path,
    caller: Option<&str>,
) -> Result<String, String> {
    let raw_url = input["url"].as_str().ok_or("Missing 'url' parameter")?;

    // Destination and URL are refused before any network I/O.
    if let Some(name) = crate::context_audit::canonical_name(resolved) {
        return Err(format!(
            "'{raw_path}' is {name}, a file whose contents reach an agent's prompt. \
             file_download never writes those. Nothing was fetched."
        ));
    }
    let url = parse_request_url(raw_url)?;
    let shown = redact(&url);
    if !is_presigned_s3_url(raw_url) {
        return Err(format!(
            "'{shown}' is not on a host file_download may fetch from. Allowed hosts: {}. \
             Nothing was fetched.",
            presigned_hosts_list()
        ));
    }

    let host = url.host_str().unwrap_or_default().to_string();
    let port = url.port_or_known_default().unwrap_or(443);
    let addrs = resolve_public(&host, port).await?;
    let client = pinned_client(&host, &addrs, DOWNLOAD_TIMEOUT_SECS)?;

    let fetched = match fetch(&client, url.clone(), &shown, DOWNLOAD_MAX_BYTES).await {
        Ok(f) => f,
        Err(e) => {
            info!(
                target: "file_download.audit",
                agent = caller.unwrap_or("unknown"),
                %host,
                path = url.path(),
                outcome = "refused",
                "file_download"
            );
            return Err(e);
        }
    };
    let size = fetched.bytes.len();
    let sha256 = {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(&fetched.bytes))
    };
    save(resolved, fetched.bytes)
        .await
        .map_err(|e| format!("'{raw_path}': {e}. The download completed but was not saved."))?;

    info!(
        target: "file_download.audit",
        agent = caller.unwrap_or("unknown"),
        %host,
        path = url.path(),
        bytes = size,
        %sha256,
        dest = %resolved.display(),
        outcome = "saved",
        "file_download"
    );
    Ok(format!(
        "Downloaded {size} bytes (sha256 {sha256}, Content-Type {}) from {shown} to '{raw_path}'.",
        fetched.content_type.as_deref().unwrap_or("not given")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const TRIPO_GET: &str = "https://tripo-data.s3.us-west-2.amazonaws.com/creation/down/1/out.glb?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=deadbeef";

    async fn refused(url: &str) -> String {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let input = serde_json::json!({ "url": url, "path": "out.glb" });
        let e = run(&input, "out.glb", &root.join("out.glb"), None)
            .await
            .unwrap_err();
        assert!(!root.join("out.glb").exists(), "nothing may be written");
        assert!(!e.contains("deadbeef"), "signature leaked: {e}");
        e
    }

    #[tokio::test]
    async fn wrong_host_is_refused() {
        let e = refused("https://evil.example.com/out.glb?X-Amz-Signature=deadbeef").await;
        assert!(e.contains("not on a host"), "{e}");
        let e = refused(
            "https://tripo-data.s3.us-west-2.amazonaws.com.evil.com/a?X-Amz-Signature=deadbeef",
        )
        .await;
        assert!(e.contains("not on a host"), "{e}");
    }

    #[tokio::test]
    async fn userinfo_is_refused() {
        let e =
            refused("https://u:p@tripo-data.s3.us-west-2.amazonaws.com/a?X-Amz-Signature=deadbeef")
                .await;
        assert!(e.contains("credentials"), "{e}");
    }

    #[tokio::test]
    async fn plain_http_is_refused() {
        let e = refused("http://tripo-data.s3.us-west-2.amazonaws.com/a?X-Amz-Signature=deadbeef")
            .await;
        assert!(e.contains("not https"), "{e}");
    }

    #[tokio::test]
    async fn a_port_is_refused() {
        let e = refused(
            "https://tripo-data.s3.us-west-2.amazonaws.com:8443/a?X-Amz-Signature=deadbeef",
        )
        .await;
        assert!(e.contains("not on a host"), "{e}");
    }

    #[tokio::test]
    async fn prompt_files_are_refused_before_fetching() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        for name in ["AGENTS.md", "soul.md", "context.md"] {
            let input = serde_json::json!({ "url": TRIPO_GET, "path": name });
            let e = run(&input, name, &root.join(name), None).await.unwrap_err();
            assert!(e.contains("reach an agent's prompt"), "{e}");
        }
    }

    /// A one-shot HTTP server on loopback returning `response` verbatim.
    /// Loopback is forbidden to the real tool, so these tests drive [`fetch`]
    /// with a plain client; the production client adds https-only and pinning.
    async fn serve_once(response: Vec<u8>) -> reqwest::Url {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let _ = sock.write_all(&response).await;
            let _ = sock.shutdown().await;
        });
        reqwest::Url::parse(&format!("http://{addr}/obj?X-Amz-Signature=deadbeef")).unwrap()
    }

    fn test_client() -> reqwest::Client {
        reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn a_redirect_is_not_followed() {
        let url = serve_once(
            b"HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/\r\nContent-Length: 0\r\n\r\n"
                .to_vec(),
        )
        .await;
        let e = fetch(&test_client(), url, "shown", 1_000)
            .await
            .err()
            .unwrap();
        assert!(e.contains("redirect") && e.contains("302"), "{e}");
    }

    #[tokio::test]
    async fn a_declared_size_over_the_cap_is_refused() {
        let url = serve_once(b"HTTP/1.1 200 OK\r\nContent-Length: 2000\r\n\r\n".to_vec()).await;
        let e = fetch(&test_client(), url, "shown", 1_000)
            .await
            .err()
            .unwrap();
        assert!(e.contains("over the download limit"), "{e}");
    }

    #[tokio::test]
    async fn a_streamed_body_over_the_cap_is_refused() {
        let mut resp = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n".to_vec();
        resp.extend(std::iter::repeat_n(b'x', 2_000));
        let url = serve_once(resp).await;
        let e = fetch(&test_client(), url, "shown", 1_000)
            .await
            .err()
            .unwrap();
        assert!(e.contains("grew past"), "{e}");
    }

    #[tokio::test]
    async fn an_s3_error_returns_only_its_code() {
        let body = "<Error><Code>AccessDenied</Code><Message>Request has expired</Message><X-Amz-Expires>900</X-Amz-Expires></Error>";
        let resp = format!(
            "HTTP/1.1 403 Forbidden\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let url = serve_once(resp.into_bytes()).await;
        let e = fetch(&test_client(), url, "shown", 1_000)
            .await
            .err()
            .unwrap();
        assert!(
            e.contains("S3 error AccessDenied: Request has expired"),
            "{e}"
        );
        assert!(!e.contains("900") && !e.contains("deadbeef"), "{e}");
    }

    #[tokio::test]
    async fn a_good_body_is_returned_whole() {
        let url = serve_once(
            b"HTTP/1.1 200 OK\r\nContent-Type: model/gltf-binary\r\nContent-Length: 5\r\n\r\nglTF!"
                .to_vec(),
        )
        .await;
        let got = fetch(&test_client(), url, "shown", 1_000).await.unwrap();
        assert_eq!(got.bytes, b"glTF!");
        assert_eq!(got.content_type.as_deref(), Some("model/gltf-binary"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_symlink_at_the_leaf_is_not_followed() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("real.txt"), b"keep").unwrap();
        std::os::unix::fs::symlink(root.join("real.txt"), root.join("link.glb")).unwrap();
        assert!(save(&root.join("link.glb"), b"new".to_vec()).await.is_err());
        assert_eq!(std::fs::read(root.join("real.txt")).unwrap(), b"keep");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_dangling_symlink_is_refused_at_resolution_and_at_write() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let target = outside.path().join("planted.glb");
        std::os::unix::fs::symlink(&target, root.join("out.glb")).unwrap();
        let e = crate::workspace_sandbox::resolve_with_policy("out.glb", &root, None, true, true)
            .unwrap_err();
        assert!(e.contains("does not exist"), "{e}");
        assert!(save(&root.join("out.glb"), b"x".to_vec()).await.is_err());
        assert!(
            !target.exists(),
            "the write must not create the link's target"
        );
    }

    #[test]
    fn paths_outside_the_workspace_are_refused_by_the_write_floor() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        for p in ["../escape.glb", "/etc/openfang-download-test.glb"] {
            assert!(
                crate::workspace_sandbox::resolve_with_policy(p, &root, None, true, true).is_err(),
                "{p} must be refused"
            );
        }
    }

    /// The write floor's read-only OpenFang paths (agent manifests, RULES.md)
    /// are refused even when the workspace root would otherwise reach them.
    #[test]
    fn protected_openfang_paths_are_refused_by_the_write_floor() {
        let h = crate::workspace_sandbox::tests::FakeHome::new();
        std::fs::create_dir_all(h.path.join("agents/someone")).unwrap();
        for p in ["agents/someone/agent.toml", "RULES.md", "config.toml"] {
            assert!(
                crate::workspace_sandbox::resolve_with_policy(p, &h.path, None, true, true)
                    .is_err(),
                "{p} must be refused"
            );
        }
    }

    #[tokio::test]
    async fn a_good_save_writes_the_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        save(&root.join("models/out.glb"), b"glTF".to_vec())
            .await
            .unwrap();
        assert_eq!(std::fs::read(root.join("models/out.glb")).unwrap(), b"glTF");
    }
}
