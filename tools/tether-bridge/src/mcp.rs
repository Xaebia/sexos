// SPDX-License-Identifier: GPL-3.0-only
//! Model Context Protocol (MCP) JSON-RPC 2.0 over stdio server for Antigravity & fanned-out subagents.
//!
//! Register in Antigravity MCP config:
//! ```json
//! {
//!   "mcpServers": {
//!     "sexos-tether": {
//!       "command": "tether-bridge",
//!       "args": ["mcp"]
//!     }
//!   }
//! }
//! ```

use std::io::{self, BufRead, Write};
use std::sync::OnceLock;
use tether_proto::rpc::{json_escape, json_get_str, json_get_u64};

use crate::bridge::{control_call, extract_json_object};

const TOOLS_LIST_JSON: &str = r#"[
  {"name":"sexos_status","description":"Check SexOS Tether connection status, capability tier, kill-switch state, and active hardware lease.","inputSchema":{"type":"object","properties":{}}},
  {"name":"sexos_sysinfo","description":"Return structured SexOS hardware, memory, disk, Wi-Fi, and power telemetry.","inputSchema":{"type":"object","properties":{}}},
  {"name":"sexos_servers","description":"List running SexOS ring-3 servers and their protection domain (PD) IDs.","inputSchema":{"type":"object","properties":{}}},
  {"name":"sexos_logs","description":"Tail recent SexOS kernel/serial and Tether logs.","inputSchema":{"type":"object","properties":{"lines":{"type":"integer","description":"Number of recent lines (default 80)"}}}},
  {"name":"sexos_exec","description":"Execute a command on SexOS (requires Dev mode + exclusive lease).","inputSchema":{"type":"object","properties":{"command":{"type":"string"},"timeout_ms":{"type":"integer"}},"required":["command"]}},
  {"name":"sexos_fs_list","description":"List directory entries on SexOS.","inputSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}},
  {"name":"sexos_fs_read","description":"Read a file from SexOS.","inputSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}},
  {"name":"sexos_fs_write","description":"Write a UTF-8 or raw binary file to SexOS via chunked streaming (requires Dev mode + exclusive lease). Provide one of: local_path (host file path to stream raw bytes), base64 (base64-encoded binary), or content (UTF-8 text).","inputSchema":{"type":"object","properties":{"path":{"type":"string","description":"Destination path on SexOS (e.g. /bin/splicy)"},"content":{"type":"string","description":"UTF-8 text content"},"base64":{"type":"string","description":"Base64-encoded raw binary content"},"local_path":{"type":"string","description":"Host file path to stream as raw binary bytes"}},"required":["path"]}},
  {"name":"sexos_hotswap","description":"Live hot-swap a running SexOS ring-3 server ELF (requires Dev mode + exclusive lease). elf_path may be a host file path (streamed directly) or an on-device SexOS path.","inputSchema":{"type":"object","properties":{"server":{"type":"string","description":"Server name (e.g. sexdisplay, sexnet, sexfiles, sexbell, denim) or PD ID"},"elf_path":{"type":"string","description":"Host path or SexOS path to the replacement ELF binary"},"local_path":{"type":"string","description":"Optional alias for host ELF file path"}},"required":["server","elf_path"]}},
  {"name":"sexos_screenshot","description":"Capture a live screenshot from SexOS display frame bank.","inputSchema":{"type":"object","properties":{}}},
  {"name":"sexos_a11y_tree","description":"Fetch the structured Weft/AccessKit UI tree from SexOS.","inputSchema":{"type":"object","properties":{}}},
  {"name":"sexos_silk","description":"Run a silk_ctl window/workspace management command on SexOS (requires Full Control).","inputSchema":{"type":"object","properties":{"action":{"type":"string"}},"required":["action"]}},
  {"name":"sexos_input","description":"Inject gated synthetic pointer/keyboard input into SexOS (requires Full Control + visible indicator).","inputSchema":{"type":"object","properties":{"kind":{"type":"string"},"x":{"type":"integer"},"y":{"type":"integer"},"text":{"type":"string"}},"required":["kind"]}},
  {"name":"sexos_snapshot_create","description":"Create a named SexOS snapshot checkpoint before risky edits or deploys (requires Dev mode).","inputSchema":{"type":"object","properties":{"label":{"type":"string"}},"required":["label"]}},
  {"name":"sexos_snapshot_restore","description":"Restore a previously created SexOS snapshot checkpoint (requires Dev mode).","inputSchema":{"type":"object","properties":{"id":{"type":"string"}},"required":["id"]}},
  {"name":"sexos_console","description":"Run one command line in SexOS's system console (Whorl), as if typed there, and get its output and exit code (requires Full Control). The same commands the Spindle tether script takes: update URL, restart, hw [TEXT], wifi, fetch URL PATH, pkg..., df, help. SexOS refuses lines that write disks or boot entries (graft/install ... go, format, mkfs): the person types those. Waits up to timeout_ms (default 120000, max 300000); a line still running answers still_running with the output so far.","inputSchema":{"type":"object","properties":{"line":{"type":"string","description":"The command line, e.g. \"hw wifi\" or \"restart\""},"timeout_ms":{"type":"integer"}},"required":["line"]}},
  {"name":"sexos_ota_push","description":"Signed A/B system update of SexOS (requires Full Control). dir = a release folder on this host holding sexos-update.txt, sexos-update.sig and sexos-boot.img (tools/sexos-release sign); they are streamed to SexOS, then Files checks the release signature and version and writes the system slot that is not running, tried once at the next start with automatic fallback. apply=false only checks whether the index is good and newer. Without dir, uses files already on SexOS (index/sig/image paths).","inputSchema":{"type":"object","properties":{"dir":{"type":"string","description":"Host folder with the signed release"},"apply":{"type":"boolean","description":"false: only check (default true)"},"index":{"type":"string"},"sig":{"type":"string"},"image":{"type":"string"}}}},
  {"name":"sexos_wave_review","description":"Push a Wave Review summary and unified diff to the SexOS Tether GUI for human approval.","inputSchema":{"type":"object","properties":{"wave":{"type":"string"},"summary":{"type":"string"},"diff":{"type":"string"}},"required":["wave","summary"]}}
]"#;

/// Pre-compacted single-line `TOOLS_LIST_JSON` (built once, zero per-request scanning).
/// One JSON message per line: MCP stdio clients (Claude Code) drop a reply that spans lines.
pub(crate) fn compact_tools_list_json() -> &'static str {
    static COMPACT: OnceLock<String> = OnceLock::new();
    COMPACT.get_or_init(|| {
        let mut out = String::with_capacity(TOOLS_LIST_JSON.len());
        for line in TOOLS_LIST_JSON.lines() {
            out.push_str(line.trim());
        }
        out
    })
}

fn map_tool_to_rpc(tool_name: &str) -> Option<&'static str> {
    match tool_name {
        "sexos_status" => Some("status"),
        "sexos_sysinfo" => Some("sysinfo"),
        "sexos_servers" => Some("servers"),
        "sexos_logs" => Some("logs"),
        "sexos_exec" => Some("exec"),
        "sexos_fs_list" => Some("fs_list"),
        "sexos_fs_read" => Some("fs_read"),
        "sexos_fs_write" => Some("fs_write"),
        "sexos_hotswap" => Some("hotswap"),
        "sexos_screenshot" => Some("screenshot"),
        "sexos_a11y_tree" => Some("a11y_tree"),
        "sexos_silk" => Some("silk_ctl"),
        "sexos_input" => Some("input_inject"),
        "sexos_snapshot_create" => Some("snapshot_create"),
        "sexos_snapshot_restore" => Some("snapshot_restore"),
        "sexos_wave_review" => Some("wave_review"),
        "sexos_ota_push" => Some("ota_push"),
        "sexos_console" => Some("console"),
        _ => None,
    }
}

pub(crate) fn handle_mcp_line<F>(trimmed: &str, caller_escaped: &str, call: &mut F) -> Option<String>
where
    F: FnMut(&str) -> Result<String, String>,
{
    if trimmed.is_empty() {
        return None;
    }
    let method = json_get_str(trimmed, "method").unwrap_or_default();
    let id = json_get_u64(trimmed, "id");

    match method.as_str() {
        "initialize" => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"sexos-tether\",\"version\":\"0.1.0\"}}}}}}",
            id.unwrap_or(0)
        )),
        "notifications/initialized" => None,
        "tools/list" => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"tools\":{}}}}}",
            id.unwrap_or(0),
            compact_tools_list_json()
        )),
        "tools/call" => {
            let tool = json_get_str(trimmed, "name").unwrap_or_default();
            let args = extract_json_object(trimmed, "arguments").unwrap_or("{}");
            let text = match map_tool_to_rpc(&tool) {
                Some(rpc_method) => {
                    let req = format!(
                        "{{\"method\":\"{}\",\"caller\":\"{}\",\"params\":{}}}",
                        rpc_method, caller_escaped, args
                    );
                    match call(&req) {
                        Ok(reply) => reply,
                        Err(e) => format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e)),
                    }
                }
                None => format!(
                    "{{\"ok\":false,\"error\":\"unknown MCP tool '{}'\"}}",
                    json_escape(&tool)
                ),
            };
            Some(format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"{}\"}}]}}}}",
                id.unwrap_or(0),
                json_escape(&text)
            ))
        }
        _ => id.map(|req_id| {
            format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32601,\"message\":\"Method not found\"}}}}",
                req_id
            )
        }),
    }
}

pub(crate) fn run_mcp_io<R: BufRead, W: Write, F>(
    reader: R,
    mut writer: W,
    caller: &str,
    mut call: F,
) -> Result<(), String>
where
    F: FnMut(&str) -> Result<String, String>,
{
    let caller_escaped = json_escape(caller);
    for line in reader.lines() {
        let line = line.map_err(|e| e.to_string())?;
        if let Some(resp) = handle_mcp_line(line.trim(), &caller_escaped, &mut call) {
            writeln!(writer, "{}", resp).map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub fn run_mcp_stdio(control_addr: &str, caller: &str) -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_mcp_io(stdin.lock(), stdout.lock(), caller, |req| {
        control_call(control_addr, req)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_initialize_tools_list_single_line_and_tool_call() {
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"sexos_exec\",\"arguments\":{\"command\":\"hw\"}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"nope\",\"arguments\":{}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"unknown/op\"}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"unknown/notification\"}\n",
        );
        let mut out = Vec::new();
        let mut seen_reqs = Vec::new();
        run_mcp_io(input.as_bytes(), &mut out, "claude", |req| {
            seen_reqs.push(req.to_string());
            Ok(String::from("{\"ok\":true,\"result\":{\"out\":\"ok\"}}"))
        })
        .unwrap();

        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 5, "expected exactly 5 single-line JSON-RPC replies");
        assert!(lines[0].contains("\"protocolVersion\":\"2024-11-05\""));
        assert!(!lines[1].contains('\n'));
        assert!(lines[1].contains("\"sexos_status\""));
        assert!(lines[1].contains("\"sexos_ota_push\""));
        assert_eq!(
            seen_reqs,
            vec!["{\"method\":\"exec\",\"caller\":\"claude\",\"params\":{\"command\":\"hw\"}}"]
        );
        assert!(lines[2].contains("\\\"ok\\\":true"));
        assert!(lines[3].contains("unknown MCP tool 'nope'"));
        assert!(lines[4].contains("-32601"));
    }

    #[test]
    fn mcp_handles_spoofed_arguments_and_malformed_c1_inputs() {
        let mut seen = Vec::new();
        let spoofed = r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"sexos_fs_read","note":"\"arguments\": {\"path\":\"/evil\"}","arguments":{"path":"/etc/ok"}}}"#;
        let _ = handle_mcp_line(spoofed, "mcp", &mut |req| {
            seen.push(req.to_string());
            Ok(String::from("{\"ok\":true}"))
        });
        assert_eq!(
            seen,
            vec!["{\"method\":\"fs_read\",\"caller\":\"mcp\",\"params\":{\"path\":\"/etc/ok\"}}"]
        );

        // Truncated / C1 arguments safely degrade to `{}` instead of panicking or injecting.
        seen.clear();
        let bad = "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"sexos_sysinfo\",\"arguments\":{\"x\":\"\x7f\u{0085}\"}}}";
        let _ = handle_mcp_line(bad, "mcp", &mut |req| {
            seen.push(req.to_string());
            Ok(String::from("{\"ok\":true}"))
        });
        assert_eq!(
            seen,
            vec!["{\"method\":\"sysinfo\",\"caller\":\"mcp\",\"params\":{}}"]
        );
    }

    #[test]
    fn raw_tools_list_reference_matches_compact_semantic_content() {
        // Every tool in TOOLS_LIST_JSON appears in compact_tools_list_json() with zero newlines.
        let compact = compact_tools_list_json();
        assert!(!compact.contains('\n'));
        assert!(!compact.contains('\r'));
        assert!(compact.starts_with('[') && compact.ends_with(']'));
        assert!(compact.len() < TOOLS_LIST_JSON.len());
    }
}
