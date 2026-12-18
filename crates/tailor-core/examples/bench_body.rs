use tailor_core::{provider::zebra_request, Agent, Provider};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let mut agent = Agent::new(Provider::Codex);
    agent.set_model(&args[1]);
    agent.push_user_message(&args[2]);
    if args.get(3).is_some_and(|s| s == "--loop") {
        let coding = args.get(4).is_some_and(|s| s == "--coding");
        if coding
            && args.get(5).is_some_and(|path| {
                sex_agent::repair::speculate(path, |name, fields| rpc(name, fields).unwrap())
            })
        {
            println!("ANSWER \"PASS\"");
            return;
        }
        return run(agent, coding);
    }
    let (req, _) = zebra_request(&agent, 8080, args.get(3).map(String::as_str)).unwrap();
    println!(
        "{}",
        std::str::from_utf8(&req.http_bytes)
            .unwrap()
            .split_once("\r\n\r\n")
            .unwrap()
            .1
    );
}

use tailor_core::{json, AgentStep, JsonValue, ProviderStreamParser, ToolRunner, Workspace};
// Only the isolated coding harness can service these host callbacks.
struct Bench(bool);
fn rpc(name: &str, fields: &[(&str, &str)]) -> Result<String, String> {
    let args = JsonValue::object(
        fields
            .iter()
            .map(|(k, v)| ((*k).into(), JsonValue::str(*v)))
            .collect(),
    );
    println!("TOOL {} {}", name, json::encode(&args));
    let mut line = String::new();
    if std::io::stdin().read_line(&mut line).unwrap() == 0 {
        std::process::exit(0)
    }
    Ok(json::parse(&line).unwrap().as_str().unwrap().to_owned())
}
impl Workspace for Bench {
    fn read_file(&mut self, path: &str) -> Result<String, String> {
        if self.0 {
            return rpc("read_file", &[("path", path)]);
        }
        let file = std::path::Path::new(path);
        if file.file_name().and_then(|x| x.to_str()) != Some(path) || file.is_symlink() {
            return Err("invalid path".into());
        }
        std::fs::read_to_string(file).map_err(|e| e.to_string())
    }
    fn write_file(&mut self, path: &str, content: &str) -> Result<(), String> {
        if self.0 {
            return rpc("write_file", &[("path", path), ("content", content)]).map(|_| ());
        }
        Err("disabled".into())
    }
    fn list_dir(&mut self, _: &str) -> Result<Vec<String>, String> {
        Err("disabled".into())
    }
}
impl ToolRunner for Bench {
    fn run_command(&mut self, program: &str, args: &str, net: bool) -> Result<String, String> {
        if self.0 && args.is_empty() && !net {
            return rpc("run_command", &[("program", program)]);
        }
        Err("disabled".into())
    }
    fn hotswap_server(&mut self, _: &str, _: &str) -> Result<String, String> {
        Err("disabled".into())
    }
}
fn run(mut agent: Agent, coding: bool) {
    if tailor_core::provider::start_zebra_reads(&mut agent) {
        drain(&mut agent, coding);
    }
    loop {
        let (req, route) = zebra_request(&agent, 8080, None).unwrap();
        println!(
            "{}",
            std::str::from_utf8(&req.http_bytes)
                .unwrap()
                .split_once("\r\n\r\n")
                .unwrap()
                .1
        );
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line).unwrap() == 0 {
            return;
        }
        let mut parser = ProviderStreamParser::new(Provider::Codex);
        let sse = format!("data: {}\n\ndata: [DONE]\n\n", line.trim());
        let wire = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{sse}",
            sse.len()
        );
        for event in parser
            .feed(wire.as_bytes())
            .into_iter()
            .chain(parser.finish())
        {
            if let tailor_core::StreamEvent::ToolCall { name, .. } = &event {
                assert!(
                    route.permits(name)
                        && (name == "read_file"
                            || coding && matches!(name.as_str(), "write_file" | "run_command"))
                )
            }
            agent.on_stream_event(&event);
        }
        if agent.finish_model_turn() == AgentStep::Idle {
            println!(
                "ANSWER {}",
                json::encode(&JsonValue::str(&agent.history().last().unwrap().text))
            );
            return;
        }
        drain(&mut agent, coding);
    }
}
fn drain(agent: &mut Agent, coding: bool) {
    loop {
        match agent.step_tools(&mut Bench(coding), &mut Bench(coding)) {
            AgentStep::AwaitingApproval(_) if coding => {
                let step = agent.resolve_approval(
                    tailor_core::ApprovalDecision::Approved,
                    &mut Bench(coding),
                    &mut Bench(coding),
                );
                assert!(matches!(step, AgentStep::ToolExecuted(_)));
            }
            AgentStep::ToolExecuted(_) => {}
            AgentStep::NeedsModelTurn => break,
            other => panic!("{other:?}"),
        }
    }
}
