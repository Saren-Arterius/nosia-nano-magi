// One request per connection. HTTP workers tokenize, format and write replies;
// the engine stays on the calling thread.
use crate::{
    CONTEXT,
    chat::{Chat, EOS, Reply},
    engine::{Engine, SLOTS},
    scheduler::{self, Queue},
    tokenizer::Tekken,
};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{RecvTimeoutError, SyncSender, sync_channel},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const MODEL: &str = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
const MAX_BODY: usize = 16 * 1024 * 1024;
const MAX_HEADERS: u64 = 32 * 1024;
const HTTP_WORKERS: usize = SLOTS * 4;
const PEER_CHECK: Duration = Duration::from_millis(100);

pub fn serve(tok: &Tekken, engine: &mut Engine, port: u16) -> Result<()> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
    eprintln!("Serving {MODEL} on http://{}", listener.local_addr()?);
    let (queue, jobs) = scheduler::queue();
    let (connections, sockets) = sync_channel(SLOTS);
    let sockets = Mutex::new(sockets);
    thread::scope(|scope| {
        let acceptor = scope.spawn(move || accept(listener, connections));
        for _ in 0..HTTP_WORKERS {
            let sockets = &sockets;
            let queue = queue.clone();
            scope.spawn(move || {
                loop {
                    // Release the receiver lock before reading any client data.
                    let next = sockets.lock().unwrap().recv();
                    let Ok(socket) = next else { break };
                    let _ = connection(tok, &queue, &socket);
                }
            });
        }
        drop(queue);
        scheduler::run(engine, jobs);
        acceptor.join().expect("HTTP accept thread panicked")
    })
}

fn accept(listener: TcpListener, connections: SyncSender<TcpStream>) -> Result<()> {
    for connection in listener.incoming() {
        let socket = match connection {
            Ok(socket) => socket,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted
                ) =>
            {
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        connections.send(socket).context("HTTP workers stopped")?;
    }
    Ok(())
}

fn connection(tok: &Tekken, queue: &Queue, socket: &TcpStream) -> Result<()> {
    let timeout = Some(Duration::from_secs(30));
    socket.set_read_timeout(timeout)?;
    socket.set_write_timeout(timeout)?;
    socket.set_nodelay(true)?;
    let mut out = socket;
    let request = read_request(BufReader::new(socket), &mut out);
    // Probe for EOF while queued or generating, even for non-streamed replies.
    // A short read timeout leaves writes blocking with their own timeout.
    socket.set_read_timeout(Some(Duration::from_millis(1)))?;
    handle(tok, queue, request, &mut out, || {
        match socket.peek(&mut [0]) {
            Ok(0) => Err(io::ErrorKind::ConnectionAborted.into()),
            Ok(_) => Ok(()),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) =>
            {
                Ok(())
            }
            Err(e) => Err(e),
        }
    })
}

fn read_request(mut input: impl BufRead, out: &mut impl Write) -> Result<(String, Vec<u8>)> {
    let mut headers = input.by_ref().take(MAX_HEADERS);
    let mut line = String::new();
    headers.read_line(&mut line)?;
    let mut request = line.split_ascii_whitespace();
    let method = request.next().context("missing method")?;
    let target = request.next().context("missing path")?;
    let path = target
        .split('?')
        .next()
        .unwrap_or_default()
        .trim_end_matches('/');
    ensure!(
        matches!(request.next(), Some("HTTP/1.0" | "HTTP/1.1")) && request.next().is_none(),
        "expected HTTP/1.x"
    );
    let route = format!("{method} {path}");
    let mut length = None;
    let mut continued = false;
    loop {
        line.clear();
        ensure!(
            headers.read_line(&mut line)? > 0,
            "missing or oversized HTTP headers"
        );
        if line == "\r\n" || line == "\n" {
            break;
        }
        let (key, value) = line.split_once(':').context("invalid HTTP header")?;
        if key.eq_ignore_ascii_case("content-length") {
            ensure!(length.is_none(), "duplicate Content-Length");
            length = Some(value.trim().parse::<usize>()?);
        } else if key.eq_ignore_ascii_case("transfer-encoding") {
            bail!("use Content-Length instead of Transfer-Encoding");
        } else if key.eq_ignore_ascii_case("expect") {
            ensure!(
                value.trim().eq_ignore_ascii_case("100-continue"),
                "unsupported expectation"
            );
            continued = true;
        }
    }
    let size = length.unwrap_or_default();
    ensure!(size <= MAX_BODY, "request exceeds 16 MiB");
    if continued {
        out.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        out.flush()?;
    }
    let mut body = vec![0; size];
    input.read_exact(&mut body)?;
    Ok((route, body))
}

struct Http<'a> {
    out: &'a mut dyn Write,
    error_status: &'static str,
    streaming: bool,
}

impl Http<'_> {
    fn json(&mut self, status: &str, data: Value) -> Result<()> {
        let body = serde_json::to_vec(&data)?;
        write!(
            self.out,
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )?;
        self.out.write_all(&body)?;
        self.out.flush()?;
        Ok(())
    }

    fn start_stream(&mut self) -> Result<()> {
        self.out.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        self.out.flush()?;
        self.streaming = true;
        Ok(())
    }

    fn event(&mut self, data: Value) -> Result<()> {
        self.out.write_all(format!("data: {data}\n\n").as_bytes())?;
        self.out.flush()?;
        Ok(())
    }

    fn done(&mut self) -> Result<()> {
        self.out.write_all(b"data: [DONE]\n\n")?;
        self.out.flush()?;
        Ok(())
    }
}

fn handle(
    tok: &Tekken,
    queue: &Queue,
    request: Result<(String, Vec<u8>)>,
    out: &mut impl Write,
    check_peer: impl Fn() -> io::Result<()>,
) -> Result<()> {
    let mut http = Http {
        out,
        error_status: "400 Bad Request",
        streaming: false,
    };
    let result = request.and_then(|(route, body)| {
        let chat =
            match route.as_str() {
                "GET /v1/models" => return http.json(
                    "200 OK",
                    json!({
                        "object":"list","data":[{"id":MODEL,"object":"model","owned_by":"mistralai",
                        "created":0,"max_model_len":CONTEXT}]
                    }),
                ),
                "POST /tokenize" | "POST /v1/tokenize" => {
                    let req: Request = serde_json::from_slice(&body)?;
                    let ids = req.tokens(tok, req.chat.has_messages())?;
                    return http.json(
                        "200 OK",
                        json!({"count":ids.len(), "tokens":ids, "max_model_len":CONTEXT}),
                    );
                }
                "POST /v1/chat/completions" => true,
                "POST /v1/completions" => false,
                _ => {
                    http.error_status = "404 Not Found";
                    bail!("unknown endpoint");
                }
            };
        let req: Request = serde_json::from_slice(&body)?;
        drop(body);
        req.complete(tok, queue, chat, &mut http, check_peer)
    });
    if let Err(error) = result {
        if error.is::<io::Error>() {
            return Err(error);
        }
        let kind = if http.error_status.starts_with('5') {
            "server_error"
        } else {
            "invalid_request_error"
        };
        let data =
            json!({"error":{"message":error.to_string(),"type":kind,"param":null,"code":null}});
        if http.streaming {
            http.event(data)?;
            http.done()?;
        } else {
            http.json(http.error_status, data)?;
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Prompt {
    Text(String),
    Ids(Vec<u32>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct Request {
    model: Option<String>,
    prompt: Option<Prompt>,
    add_special_tokens: Option<bool>,
    #[serde(flatten)]
    chat: Chat,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    min_tokens: Option<usize>,
    temperature: Option<f64>,
    n: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Value,
    #[serde(default)]
    ignore_eos: bool,
    stop: Option<Stop>,
    #[serde(default)]
    echo: bool,
    logprobs: Option<u32>,
    prompt_logprobs: Option<u32>,
    cache_salt: Option<String>,
}

impl Request {
    fn tokens(&self, tok: &Tekken, chat: bool) -> Result<Vec<u32>> {
        ensure!(
            self.model.as_deref().is_none_or(|name| name == MODEL),
            "this endpoint serves only {MODEL}"
        );
        if chat {
            ensure!(self.prompt.is_none(), "expected messages only");
            return self.chat.encode(tok);
        }
        ensure!(!self.chat.has_messages(), "expected prompt only");
        match self.prompt.as_ref().context("missing prompt")? {
            Prompt::Text(text) => {
                let mut ids = Vec::new();
                if self.add_special_tokens.unwrap_or(true) {
                    ids.push(1);
                }
                tok.encode(text, &mut ids)?;
                Ok(ids)
            }
            Prompt::Ids(ids) => {
                for &id in ids {
                    tok.piece(id)?;
                }
                Ok(ids.clone())
            }
        }
    }

    fn score_prompt(&self) -> bool {
        self.logprobs.is_some() || self.prompt_logprobs.is_some()
    }

    fn validate_options(&self, chat: bool) -> Result<Vec<String>> {
        ensure!(
            self.temperature.unwrap_or_default() == 0.0 && self.n.unwrap_or(1) == 1,
            "only greedy decoding with n=1 is supported"
        );
        let tools = chat && self.chat.tools_enabled();
        ensure!(!(self.stream && tools), "tool calls require stream=false");
        let score = self.score_prompt();
        ensure!(
            !chat || !(self.echo || score),
            "echo and prompt scoring require /v1/completions"
        );
        ensure!(
            !score || !self.stream,
            "prompt scoring requires stream=false"
        );
        ensure!(
            self.logprobs.is_none() || self.echo,
            "only echoed prompt logprobs are available"
        );
        ensure!(
            self.prompt_logprobs.is_none_or(|n| n == 0),
            "only prompt_logprobs=0 is supported"
        );
        let stops = match &self.stop {
            None => Vec::new(),
            Some(Stop::One(s)) => vec![s.clone()],
            Some(Stop::Many(v)) => v.clone(),
        };
        ensure!(
            stops.len() <= 4 && stops.iter().all(|s| (1..=256).contains(&s.len())),
            "expected up to 4 stop strings of 1..256 bytes"
        );
        ensure!(
            !score || stops.is_empty(),
            "cannot interrupt prompt scoring with stop strings"
        );
        Ok(stops)
    }

    fn complete(
        mut self,
        tok: &Tekken,
        queue: &Queue,
        chat: bool,
        http: &mut Http,
        check_peer: impl Fn() -> io::Result<()>,
    ) -> Result<()> {
        let stops = self.validate_options(chat)?;
        let ids: Arc<[u32]> = self.tokens(tok, chat)?.into();
        let limit = self
            .max_completion_tokens
            .or(self.max_tokens)
            .unwrap_or(if chat { 8192 } else { 16 });
        let min = self.min_tokens.unwrap_or_default();
        ensure!(
            !ids.is_empty()
                && limit > 0
                && min <= limit
                && ids.len() <= CONTEXT
                && limit <= CONTEXT - ids.len(),
            "expected a nonempty prompt, min_tokens <= max_tokens and total tokens <= {CONTEXT}"
        );
        ensure!(
            ids.iter().all(|&id| id < 262144),
            "token outside Nano vocabulary"
        );
        let min_eos = if self.ignore_eos { limit } else { min };
        let score = self.score_prompt();
        let mut reply = Reply::new(chat, chat && self.chat.tools_enabled(), stops);
        let response = Completion::new(chat);
        let echo = if self.echo {
            decode_prompt(tok, &ids)?
        } else {
            String::new()
        };

        http.error_status = "503 Service Unavailable";
        let output = queue.submit(scheduler::Request {
            prompt: scheduler::Prompt {
                ids: ids.clone(),
                cache_salt: self.cache_salt.take(),
            },
            min_tokens: min_eos,
            limit,
            score,
        })?;
        http.error_status = "500 Internal Server Error";
        if self.stream {
            http.start_stream()?;
            if chat {
                http.event(response.chunk(json!({"role":"assistant"}), None))?;
            } else if !echo.is_empty() {
                http.event(response.chunk(json!(echo), None))?;
            }
        }

        let mut generated = 0;
        let mut eos = false;
        let mut sent = (0, 0);
        let (cached, scores) = receive(output, check_peer, |id| {
            generated += 1;
            eos = id == EOS && !self.ignore_eos && generated >= min;
            reply.push(id, tok.piece(id)?, generated >= min);
            if self.stream {
                response.emit(http, &reply, &mut sent)?;
            }
            Ok(reply.stopped)
        })?;
        reply.flush();
        let reason = if !eos && !reply.stopped {
            "length"
        } else if reply.has_calls() {
            "tool_calls"
        } else {
            "stop"
        };
        let usage = json!({
            "prompt_tokens":ids.len(), "completion_tokens":generated, "total_tokens":ids.len()+generated,
            "prompt_tokens_details":{"cached_tokens":cached},
            "completion_tokens_details":{"reasoning_tokens":reply.reasoning_tokens}
        });
        if self.stream {
            response.emit(http, &reply, &mut sent)?;
            let empty = if chat { json!({}) } else { json!("") };
            http.event(response.chunk(empty, Some(reason)))?;
            if self.stream_options["include_usage"] == true {
                http.event(response.envelope(true, vec![], Some(usage)))?;
            }
            return http.done();
        }
        let mut choice = json!({"index":0, "finish_reason":reason, "logprobs":null});
        if chat {
            choice["message"] = reply.message();
        } else {
            choice["text"] = Value::String(echo + &reply.content);
        }
        if score {
            self.attach_scores(tok, &ids, &scores, &mut choice)?;
        }
        http.json(
            "200 OK",
            response.envelope(false, vec![choice], Some(usage)),
        )
    }

    fn attach_scores(
        &self,
        tok: &Tekken,
        ids: &[u32],
        scores: &[f32],
        choice: &mut Value,
    ) -> Result<()> {
        ensure!(
            scores.len() == ids.len() && scores.iter().skip(1).all(|p| p.is_finite()),
            "invalid prompt scores from engine"
        );
        if self.logprobs.is_some() {
            choice["logprobs"] = echo_logprobs(tok, ids, scores)?;
        }
        if self.prompt_logprobs.is_some() {
            choice["prompt_logprobs"] = Value::Array(
                ids.iter()
                    .enumerate()
                    .map(|(i, id)| {
                        if i == 0 {
                            Value::Null
                        } else {
                            json!({(id.to_string()): {"logprob":scores[i]}})
                        }
                    })
                    .collect(),
            );
        }
        Ok(())
    }
}

// Dropping the output on a stop string, failed write or disconnected peer
// cancels the job. A closed channel alone is never a successful completion.
fn receive(
    output: scheduler::Output,
    check_peer: impl Fn() -> io::Result<()>,
    mut emit: impl FnMut(u32) -> Result<bool>,
) -> Result<(usize, Vec<f32>)> {
    let mut scores = Vec::new();
    let mut next_check = Instant::now() + PEER_CHECK;
    loop {
        let wait = next_check.saturating_duration_since(Instant::now());
        if wait.is_zero() {
            check_peer()?;
            next_check = Instant::now() + PEER_CHECK;
            continue;
        }
        let chunk = match output.rx.recv_timeout(wait) {
            Ok(result) => result?,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => {
                bail!("generation interrupted or client too slow")
            }
        };
        if !chunk.scores.is_empty() {
            scores = chunk.scores;
        }
        for id in chunk.ids {
            if emit(id)? {
                return Ok((chunk.cached_tokens, scores));
            }
        }
        if chunk.finished {
            return Ok((chunk.cached_tokens, scores));
        }
    }
}

fn decode_prompt(tok: &Tekken, ids: &[u32]) -> Result<String> {
    let mut bytes = Vec::new();
    for &id in ids {
        if id >= 1000 {
            bytes.extend_from_slice(tok.piece(id)?);
        }
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

// The engine scores the prompt only. Do not invent a probability or a
// top-k distribution for generated tokens. BOS has no preceding logits.
fn echo_logprobs(tok: &Tekken, ids: &[u32], scores: &[f32]) -> Result<Value> {
    let mut pieces = Vec::with_capacity(ids.len());
    let mut offsets = Vec::with_capacity(ids.len());
    let mut offset = 0;
    for &id in ids {
        let piece = tok.piece(id)?;
        pieces.push(String::from_utf8_lossy(piece));
        offsets.push(offset);
        if id >= 1000 {
            offset += piece.iter().filter(|&&b| b & 0xc0 != 0x80).count();
        }
    }
    let mut logprobs = json!(scores);
    logprobs[0] = Value::Null;
    Ok(
        json!({"tokens":pieces, "token_logprobs":logprobs, "text_offset":offsets, "top_logprobs":null}),
    )
}

struct Completion {
    id: String,
    created: u64,
    chat: bool,
}

impl Completion {
    fn new(chat: bool) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let prefix = if chat { "chatcmpl" } else { "cmpl" };
        Self {
            id: format!("{prefix}-{created}-{number}"),
            created,
            chat,
        }
    }

    fn envelope(&self, stream: bool, choices: Vec<Value>, usage: Option<Value>) -> Value {
        let object = match (self.chat, stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            _ => "text_completion",
        };
        json!({"id":self.id, "object":object, "created":self.created, "model":MODEL,
            "choices":choices, "usage":usage})
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        let key = if self.chat { "delta" } else { "text" };
        self.envelope(
            true,
            vec![json!({"index":0,(key):delta,"finish_reason":finish,"logprobs":null})],
            None,
        )
    }

    fn emit(&self, http: &mut Http, reply: &Reply, sent: &mut (usize, usize)) -> Result<()> {
        let content = &reply.content[sent.0..];
        let reasoning = &reply.reasoning[sent.1..];
        if !content.is_empty() || !reasoning.is_empty() {
            let delta = if !self.chat {
                json!(content)
            } else if !reasoning.is_empty() {
                json!({"reasoning_content":reasoning})
            } else {
                json!({"content":content})
            };
            http.event(self.chunk(delta, None))?;
            *sent = (reply.content.len(), reply.reasoning.len());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_cache_salt_is_explicit_and_never_trimmed() {
        let parse = |value| serde_json::from_value::<Request>(value).unwrap().cache_salt;
        assert_eq!(parse(json!({})), None);
        assert_eq!(parse(json!({"cache_salt":""})).as_deref(), Some(""));
        assert_eq!(parse(json!({"cache_salt":" A "})).as_deref(), Some(" A "));
    }

    #[test]
    fn disconnect_is_detected_before_any_output_arrives() {
        let (queue, _pending) = scheduler::queue();
        let output = queue
            .submit(scheduler::Request {
                prompt: scheduler::Prompt {
                    ids: Arc::from([1]),
                    cache_salt: None,
                },
                min_tokens: 0,
                limit: 1,
                score: false,
            })
            .unwrap();
        let error = receive(
            output,
            || Err(io::ErrorKind::ConnectionAborted.into()),
            |_| panic!("no tokens expected"),
        )
        .unwrap_err();
        assert_eq!(
            error.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::ConnectionAborted
        );
    }
}
