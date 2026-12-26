// gateway/src/bench/speed_safety.rs
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Safety rails for `locaility bench speed` (issue #85):
//!
//! 1. Default overnight execution window (overridden with `--now`).
//! 2. `nice -n` priority lowering for `llama-bench` subprocesses.
//! 3. Chunked `/events/wait` busy-wait loop (`<= 300s` per call) that never
//!    cancels or interrupts in-flight requests.
//! 4. Local-only (`node == "local"`) slot snapshot, unload, and restore by
//!    explicit slot name (never `{"all": true}`).

use std::path::Path;
#[cfg(unix)]
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::http_client::{get_json, post_json};

/// Upper bound enforced by `events_http::WAIT_TIMEOUT_MAX`, in seconds.
pub const MAX_EVENT_WAIT_S: f64 = 300.0;
const STATUS_TIMEOUT_S: f64 = 10.0;
const UNLOAD_TIMEOUT_S: f64 = 30.0;
const LOAD_TIMEOUT_S: f64 = 120.0;
const LOCAL_NODE: &str = "local";

/// A `(slot, model)` pair loaded locally before a benchmark run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedSlot {
    pub slot: String,
    pub model: String,
}

/// Parse `"HH:MM"` into minutes since midnight (`0..1440`).
pub fn parse_hm(s: &str) -> Result<u32, String> {
    let s = s.trim();
    let (h, m) = s
        .split_once(':')
        .ok_or_else(|| format!("expected HH:MM, got '{s}'"))?;
    let hour: u32 = h
        .trim()
        .parse()
        .map_err(|_| format!("invalid hour in '{s}'"))?;
    let minute: u32 = m
        .trim()
        .parse()
        .map_err(|_| format!("invalid minute in '{s}'"))?;
    if hour > 23 {
        return Err(format!("hour out of range in '{s}'"));
    }
    if minute > 59 {
        return Err(format!("minute out of range in '{s}'"));
    }
    Ok(hour * 60 + minute)
}

/// True when `now_min` falls inside `[start_hm, end_hm)`.
/// Handles wrap-around windows such as `22:00..06:00` and open windows (`start == end`).
pub fn in_window(now_min: u32, start_hm: &str, end_hm: &str) -> Result<bool, String> {
    let now = now_min.min(1439);
    let start = parse_hm(start_hm)?;
    let end = parse_hm(end_hm)?;
    if start == end {
        return Ok(true);
    }
    if start < end {
        Ok(now >= start && now < end)
    } else {
        Ok(now >= start || now < end)
    }
}

/// Evaluate the execution window at an explicit minute, honoring `--now`.
pub fn check_window_at(
    now_min: u32,
    start_hm: &str,
    end_hm: &str,
    override_now: bool,
) -> Result<(), String> {
    if override_now {
        return Ok(());
    }
    if in_window(now_min, start_hm, end_hm)? {
        Ok(())
    } else {
        Err(format!(
            "outside benchmark window {start_hm}..{end_hm} (pass --now to override)"
        ))
    }
}

/// Evaluate the execution window against the local wall clock.
pub fn check_window(start_hm: &str, end_hm: &str, override_now: bool) -> Result<(), String> {
    check_window_at(current_local_minutes(), start_hm, end_hm, override_now)
}

/// Current local time in minutes since midnight, falling back to UTC.
pub fn current_local_minutes() -> u32 {
    if let Ok(out) = Command::new("date")
        .arg("+%H:%M")
        .stderr(Stdio::null())
        .output()
    {
        if out.status.success() {
            if let Ok(s) = String::from_utf8(out.stdout) {
                if let Ok(min) = parse_hm(&s) {
                    return min;
                }
            }
        }
    }
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs();
    ((secs % 86_400) / 60) as u32
}

/// Run `bin argv...` wrapped in `nice -n <nice_level>` when supported.
pub fn exec_llama_bench_niced(
    bin: &Path,
    argv: &[String],
    nice_level: i32,
) -> Result<String, String> {
    let mut cmd = if use_nice(nice_level) {
        let mut c = Command::new("nice");
        c.arg("-n").arg(nice_level.to_string()).arg(bin);
        c
    } else {
        Command::new(bin)
    };
    cmd.args(argv);
    let out = cmd
        .output()
        .map_err(|e| format!("failed to run {}: {e}", bin.display()))?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    if out.status.success() {
        Ok(stdout)
    } else {
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        let msg = if stderr.trim().is_empty() {
            stdout
        } else {
            stderr
        };
        Err(format!(
            "llama-bench exited with {}: {}",
            out.status,
            msg.trim()
        ))
    }
}

fn use_nice(nice_level: i32) -> bool {
    #[cfg(unix)]
    {
        nice_level > 0 && find_in_path("nice").is_some()
    }
    #[cfg(not(unix))]
    {
        let _ = nice_level;
        false
    }
}

#[cfg(unix)]
fn find_in_path(prog: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|d| d.join(prog))
        .find(|p| p.is_file())
}

fn is_local_node(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.trim().is_empty() || s.eq_ignore_ascii_case(LOCAL_NODE),
        _ => false,
    }
}

fn slots_array(slots_json: &Value) -> &[Value] {
    if let Some(arr) = slots_json.as_array() {
        arr.as_slice()
    } else if let Some(arr) = slots_json.get("slots").and_then(Value::as_array) {
        arr.as_slice()
    } else {
        &[]
    }
}

/// True when any local slot has `in_flight > 0`, any queue model has waiting
/// or in-flight requests, or any local hold is active.
pub fn is_gateway_busy(slots_json: &Value, queue_json: &Value) -> bool {
    for slot in slots_array(slots_json) {
        if !is_local_node(slot.get("node")) {
            continue;
        }
        if slot.get("in_flight").and_then(Value::as_u64).unwrap_or(0) > 0 {
            return true;
        }
    }
    if let Some(models) = queue_json.get("models").and_then(Value::as_object) {
        for entry in models.values() {
            let waiting = entry.get("waiting").and_then(Value::as_u64).unwrap_or(0);
            let in_flight = entry.get("in_flight").and_then(Value::as_u64).unwrap_or(0);
            if waiting > 0 || in_flight > 0 {
                return true;
            }
        }
    }
    if let Some(holds) = queue_json.get("holds").and_then(Value::as_array) {
        if holds.iter().any(|h| is_local_node(h.get("node"))) {
            return true;
        }
    }
    false
}

/// Snapshot `(slot, model)` pairs currently ready on the local host only.
/// Remote worker slots are never included.
pub fn snapshot_local_loaded_slots(slots_json: &Value) -> Vec<LoadedSlot> {
    let mut out = Vec::new();
    for slot in slots_array(slots_json) {
        if !is_local_node(slot.get("node")) {
            continue;
        }
        if slot.get("state").and_then(Value::as_str) != Some("ready") {
            continue;
        }
        let Some(name) = slot.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Some(model) = slot
            .get("model")
            .and_then(Value::as_str)
            .filter(|m| !m.trim().is_empty())
        else {
            continue;
        };
        out.push(LoadedSlot {
            slot: name.to_string(),
            model: model.to_string(),
        });
    }
    out.sort_by(|a, b| a.slot.cmp(&b.slot));
    out
}

/// Wait until the live gateway is idle using chunked `/events/wait` calls
/// (`<= 300s` per request) up to `busy_timeout_s`. Never cancels requests.
pub async fn wait_until_idle(
    gateway_url: &str,
    headers: &[(&str, String)],
    busy_timeout_s: u64,
) -> Result<(), String> {
    let base = gateway_url.trim_end_matches('/');
    let deadline = Instant::now() + Duration::from_secs(busy_timeout_s);
    loop {
        let (_, slots) =
            get_json(&format!("{base}/admin/slots"), headers, STATUS_TIMEOUT_S).await?;
        let (_, queue) =
            get_json(&format!("{base}/admin/queue"), headers, STATUS_TIMEOUT_S).await?;
        if !is_gateway_busy(&slots, &queue) {
            return Ok(());
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(format!(
                "gateway stayed busy for {busy_timeout_s}s; aborting without interrupting requests"
            ));
        }
        let remaining = deadline.saturating_duration_since(now).as_secs_f64();
        let chunk = remaining.clamp(0.05, MAX_EVENT_WAIT_S);
        let url =
            format!("{base}/events/wait?types=drained,idle&immediate=false&timeout_s={chunk:.2}");
        let _ = get_json(&url, headers, chunk + 5.0).await;
    }
}

/// Unload each named local slot individually (`{"slot": name}`), never `{"all": true}`.
pub async fn unload_local_slots(
    gateway_url: &str,
    headers: &[(&str, String)],
    slots: &[LoadedSlot],
) -> Result<(), String> {
    let base = gateway_url.trim_end_matches('/');
    for s in slots {
        let (status, _) = post_json(
            &format!("{base}/admin/unload"),
            headers,
            &json!({ "slot": s.slot }),
            UNLOAD_TIMEOUT_S,
        )
        .await?;
        if !(200..300).contains(&status) {
            return Err(format!("unload slot '{}' returned HTTP {status}", s.slot));
        }
    }
    Ok(())
}

/// Restore the pre-benchmark local slots, unloading any slot whose loaded model
/// changed during the run. Returns warnings (empty on full success).
pub async fn restore_local_slots(
    gateway_url: &str,
    headers: &[(&str, String)],
    before: &[LoadedSlot],
    current_slots_json: &Value,
) -> Vec<String> {
    let base = gateway_url.trim_end_matches('/');
    let mut warnings = Vec::new();
    let current = snapshot_local_loaded_slots(current_slots_json);
    let stale: Vec<LoadedSlot> = current
        .into_iter()
        .filter(|cur| {
            before
                .iter()
                .find(|b| b.slot == cur.slot)
                .is_none_or(|b| b.model != cur.model)
        })
        .collect();
    if let Err(e) = unload_local_slots(base, headers, &stale).await {
        warnings.push(format!("cleanup unload failed: {e}"));
    }
    for s in before {
        match post_json(
            &format!("{base}/admin/load"),
            headers,
            &json!({ "model": s.model, "slot": s.slot }),
            LOAD_TIMEOUT_S,
        )
        .await
        {
            Ok((status, _)) if (200..300).contains(&status) => {}
            Ok((status, _)) => warnings.push(format!(
                "restore slot '{}' ({}) returned HTTP {status}",
                s.slot, s.model
            )),
            Err(e) => warnings.push(format!(
                "restore slot '{}' ({}) failed: {e}",
                s.slot, s.model
            )),
        }
    }
    warnings
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use std::sync::{Arc, Mutex};
    use tokio::net::TcpListener;

    #[test]
    fn window_handles_normal_wrap_and_override() {
        assert!(in_window(120, "02:00", "08:00").unwrap());
        assert!(!in_window(480, "02:00", "08:00").unwrap());
        assert!(!in_window(720, "02:00", "08:00").unwrap());
        assert!(in_window(1380, "22:00", "06:00").unwrap());
        assert!(in_window(300, "22:00", "06:00").unwrap());
        assert!(!in_window(720, "22:00", "06:00").unwrap());
        assert!(in_window(720, "00:00", "00:00").unwrap());
        assert!(check_window_at(720, "02:00", "08:00", false).is_err());
        assert!(check_window_at(720, "02:00", "08:00", true).is_ok());
    }

    #[test]
    fn busy_and_snapshot_ignore_remote_workers() {
        let slots = json!({
            "slots": [
                { "name": "slot1", "node": "local", "state": "ready", "model": "qwen4", "in_flight": 0 },
                { "name": "worker-gpu", "node": "worker-3900x", "state": "ready", "model": "qwen3-0.6b", "in_flight": 2 }
            ]
        });
        let queue_idle =
            json!({ "models": { "qwen4": { "waiting": 0, "in_flight": 0 } }, "holds": [] });
        assert!(!is_gateway_busy(&slots, &queue_idle));
        let snap = snapshot_local_loaded_slots(&slots);
        assert_eq!(
            snap,
            vec![LoadedSlot {
                slot: "slot1".to_string(),
                model: "qwen4".to_string()
            }]
        );

        let queue_busy =
            json!({ "models": { "qwen4": { "waiting": 1, "in_flight": 0 } }, "holds": [] });
        assert!(is_gateway_busy(&slots, &queue_busy));
    }

    #[tokio::test]
    async fn unload_restore_targets_local_slots_only_and_never_sends_all() {
        let calls = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
        let c1 = Arc::clone(&calls);
        let c2 = Arc::clone(&calls);
        let app = Router::new()
            .route(
                "/admin/unload",
                post(move |Json(body): Json<Value>| {
                    let c = Arc::clone(&c1);
                    async move {
                        c.lock().unwrap().push(("unload".to_string(), body));
                        Json(json!({"slots": []}))
                    }
                }),
            )
            .route(
                "/admin/load",
                post(move |Json(body): Json<Value>| {
                    let c = Arc::clone(&c2);
                    async move {
                        c.lock().unwrap().push(("load".to_string(), body));
                        Json(json!({"ok": true}))
                    }
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let base = format!("http://{addr}");
        let before = vec![LoadedSlot {
            slot: "slot1".to_string(),
            model: "qwen4".to_string(),
        }];
        unload_local_slots(&base, &[], &before).await.unwrap();
        let current = json!({
            "slots": [
                { "name": "slot1", "node": "local", "state": "ready", "model": "qwen3-coder" },
                { "name": "worker-gpu", "node": "worker-3900x", "state": "ready", "model": "qwen3-0.6b" }
            ]
        });
        let warnings = restore_local_slots(&base, &[], &before, &current).await;
        assert!(warnings.is_empty());
        let log = calls.lock().unwrap();
        assert_eq!(log.len(), 3);
        assert!(log.iter().all(|(_, b)| b.get("all").is_none()));
        assert_eq!(log[0], ("unload".to_string(), json!({"slot": "slot1"})));
        assert_eq!(log[1], ("unload".to_string(), json!({"slot": "slot1"})));
        assert_eq!(
            log[2],
            (
                "load".to_string(),
                json!({"model": "qwen4", "slot": "slot1"})
            )
        );
    }

    #[tokio::test]
    async fn wait_until_idle_times_out_without_interrupting() {
        let mutated = Arc::new(Mutex::new(false));
        let m_clone = Arc::clone(&mutated);
        let app = Router::new()
            .route(
                "/admin/slots",
                get(|| async {
                    Json(json!({"slots": [{"name": "slot1", "node": "local", "in_flight": 1}]}))
                }),
            )
            .route(
                "/admin/queue",
                get(|| async { Json(json!({"models": {}, "holds": []})) }),
            )
            .route(
                "/events/wait",
                get(|| async { Json(json!({"matched": false})) }),
            )
            .route(
                "/admin/unload",
                post(move || {
                    let m = Arc::clone(&m_clone);
                    async move {
                        *m.lock().unwrap() = true;
                        Json(json!({}))
                    }
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let err = wait_until_idle(&format!("http://{addr}"), &[], 0)
            .await
            .unwrap_err();
        assert!(err.contains("stayed busy"));
        assert!(!*mutated.lock().unwrap());
    }

    #[test]
    fn bench_agent_excluded_from_usage_roi_and_effort() {
        let dir = crate::kit::test_env::unique_temp_dir("locaility-bench-usage-excl");
        let db = crate::usage::UsageDb::new(&dir).unwrap();
        let mut real = crate::usage::UsageRecord {
            kind: "local".to_string(),
            agent: Some("opencode".to_string()),
            model: Some("qwen4".to_string()),
            prompt_tokens: Some(100),
            completion_tokens: Some(50),
            latency_ms: Some(1000),
            ..Default::default()
        };
        let mut bench = crate::usage::UsageRecord {
            kind: "local".to_string(),
            agent: Some("locaility-bench".to_string()),
            model: Some("qwen4".to_string()),
            prompt_tokens: Some(9000),
            completion_tokens: Some(9000),
            latency_ms: Some(1000),
            ..Default::default()
        };
        assert!(db.append_record_sync(&mut real));
        assert!(db.append_record_sync(&mut bench));
        let conn = db.conn.lock().unwrap();
        let effort_n: i64 = conn
            .query_row("SELECT COUNT(*) FROM effort_events", [], |r| r.get(0))
            .unwrap();
        assert_eq!(effort_n, 1);
        drop(conn);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let rep = rt.block_on(db.report(None, "model"));
        assert_eq!(rep["local_requests"], 1);
        assert_eq!(rep["completion_tokens"], 50);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
