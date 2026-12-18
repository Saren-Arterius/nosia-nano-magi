// One request per connection. HTTP workers tokenize, format and write replies;
// the engine stays on the calling thread.
use crate::{
    CONTEXT,
    chat::{Chat, EOS, Reply, StreamPosition},
    engine::{Decoding, Engine, SLOTS},
    scheduler::{self, Queue},
    tokenizer::Tekken,
};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    env, fs,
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
use subtle::ConstantTimeEq;

const MODEL: &str = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
const MAX_BODY: usize = 16 * 1024 * 1024;
const MAX_HEADERS: u64 = 32 * 1024;
const HTTP_WORKERS: usize = SLOTS * 4;
const PEER_CHECK: Duration = Duration::from_millis(100);

pub struct Access {
    bind: Ipv4Addr,
    key: Option<String>,
}

impl Access {
    pub fn from_env() -> Result<Self> {
        let bind = match env::var("NANO_BIND") {
            Ok(value) => value.parse().context("NANO_BIND must be an IPv4 address")?,
            Err(env::VarError::NotPresent) => Ipv4Addr::LOCALHOST,
            Err(e) => return Err(e.into()),
        };
        let key = env::var_os("NANO_API_KEY_FILE")
            .map(fs::read_to_string)
            .transpose()
            .context("cannot read NANO_API_KEY_FILE")?;
        Self::new(bind, key)
    }

    fn new(bind: Ipv4Addr, key: Option<String>) -> Result<Self> {
        ensure!(
            bind.is_loopback() || key.is_some(),
            "set NANO_API_KEY_FILE for network access"
        );
        let key = key.map(|s| s.trim_end_matches(['\r', '\n']).to_owned());
        if let Some(key) = &key {
            ensure!(
                (32..=256).contains(&key.len()) && key.bytes().all(|b| b.is_ascii_graphic()),
                "expected a single API key of 32 to 256 printable ASCII bytes without spaces"
            );
        }
        Ok(Self { bind, key })
    }

    fn accepts(&self, value: &str) -> bool {
        let Some(key) = &self.key else { return true };
        value.trim().split_once(' ').is_some_and(|(scheme, token)| {
            scheme.eq_ignore_ascii_case("Bearer")
                && bool::from(key.as_bytes().ct_eq(token.trim_start().as_bytes()))
        })
    }
}

pub fn serve(
    tok: &Tekken,
    engine: &mut Engine,
    port: u16,
    sessions: usize,
    access: &Access,
) -> Result<()> {
    let listener = TcpListener::bind((access.bind, port))?;
    eprintln!("Serving {MODEL} on http://{}", listener.local_addr()?);
    let (queue, jobs) = scheduler::queue_for(sessions);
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
                    let _ = connection(tok, &queue, &socket, access);
                }
            });
        }
        drop(queue);
        scheduler::run(engine, jobs, sessions);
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

// One deadline for the whole HTTP request, including slow partial headers.
struct RequestReader<'a> {
    socket: &'a TcpStream,
    deadline: Instant,
}

impl Read for RequestReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.socket.set_read_timeout(Some(remaining))?;
        self.socket.read(buf)
    }
}

fn connection(tok: &Tekken, queue: &Queue, socket: &TcpStream, access: &Access) -> Result<()> {
    let timeout = Duration::from_secs(30);
    let input = BufReader::new(RequestReader {
        socket,
        deadline: Instant::now() + timeout,
    });
    socket.set_write_timeout(Some(timeout))?;
    socket.set_nodelay(true)?;
    let mut out = socket;
    let Some(request) = read_request(input, &mut out, access).transpose() else {
        return Ok(());
    };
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

fn read_request(
    mut input: impl BufRead,
    out: &mut impl Write,
    access: &Access,
) -> Result<Option<(String, Vec<u8>)>> {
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
    let mut authorized = None;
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
        if key.eq_ignore_ascii_case("authorization") {
            ensure!(authorized.is_none(), "duplicate Authorization");
            authorized = Some(access.accepts(value));
        } else if key.eq_ignore_ascii_case("content-length") {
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
    // Reject unauthenticated requests before 100 Continue or allocating a body.
    if route != "GET /health" && access.key.is_some() && authorized != Some(true) {
        let mut http = Http {
            out,
            error_status: "401 Unauthorized",
            streaming: false,
        };
        http.json(
            "401 Unauthorized",
            json!({"error":{"message":"invalid or missing API key","type":"authentication_error"}}),
        )?;
        return Ok(None);
    }
    let size = length.unwrap_or_default();
    ensure!(
        route != "GET /health" || size == 0,
        "unexpected health check body"
    );
    ensure!(size <= MAX_BODY, "request exceeds 16 MiB");
    if continued {
        out.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        out.flush()?;
    }
    let mut body = vec![0; size];
    input.read_exact(&mut body)?;
    Ok(Some((route, body)))
}

struct Http<'a> {
    out: &'a mut dyn Write,
    error_status: &'static str,
    streaming: bool,
}

impl Http<'_> {
    fn metrics(&mut self, body: &str) -> Result<()> {
        write!(
            self.out,
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )?;
        self.out.write_all(body.as_bytes())?;
        self.out.flush()?;
        Ok(())
    }

    fn json(&mut self, status: &str, data: Value) -> Result<()> {
        let body = serde_json::to_vec(&data)?;
        let challenge = if status == "401 Unauthorized" {
            "WWW-Authenticate: Bearer\r\n"
        } else {
            ""
        };
        write!(
            self.out,
            "HTTP/1.1 {status}\r\n{challenge}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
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
                "GET /health" => return http.json("200 OK", json!({"status":"ok"})),
                "GET /metrics" => return http.metrics(&queue.metrics.render()),
                "GET /version" => {
                    return http.json(
                        "200 OK",
                        json!({
                            "version": concat!("Nosia Nano ", env!("CARGO_PKG_VERSION")),
                            "engine": "nosia-nano",
                        }),
                    );
                }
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
    seed: Option<i64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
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

    fn validate_options(&self, chat: bool) -> Result<(Vec<String>, Decoding)> {
        ensure!(self.n.unwrap_or(1) == 1, "only n=1 is supported");
        let decoding = Decoding::new(self.temperature, self.seed, self.top_k, self.top_p)?;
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
        Ok((stops, decoding))
    }

    fn complete(
        mut self,
        tok: &Tekken,
        queue: &Queue,
        chat: bool,
        http: &mut Http,
        check_peer: impl Fn() -> io::Result<()>,
    ) -> Result<()> {
        let (stops, mut decoding) = self.validate_options(chat)?;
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
        decoding.min_tokens = if self.ignore_eos { limit } else { min };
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
            decoding,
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
        let mut sent = StreamPosition::default();
        let (cached, scores) = receive(output, check_peer, |id| {
            generated += 1;
            eos = id == EOS && !self.ignore_eos && generated >= min;
            reply.push(id, tok.piece(id)?, generated >= min);
            if self.stream {
                response.emit(http, &reply, &mut sent)?;
            }
            Ok(reply.stopped)
        })?;
        let reason = reply.finish(eos)?;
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

// A matched stop string ends generation successfully. A failed write or a
// disconnected peer drops the output and cancels the job.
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
                output.stop();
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

    fn emit(&self, http: &mut Http, reply: &Reply, sent: &mut StreamPosition) -> Result<()> {
        if let Some(delta) = reply.delta(sent) {
            http.event(self.chunk(delta, None))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_deadline_applies_even_when_more_data_arrives() -> Result<()> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let mut client = TcpStream::connect(listener.local_addr()?)?;
        let (server, _) = listener.accept()?;
        let mut reader = RequestReader {
            socket: &server,
            deadline: Instant::now() + Duration::from_secs(2),
        };
        client.write_all(b"ab")?;
        reader.read_exact(&mut [0])?;
        reader.deadline = Instant::now();
        assert_eq!(
            reader.read(&mut [0]).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        Ok(())
    }

    #[test]
    fn public_listeners_require_a_secret_and_loopback_still_works() {
        let secret = "0123456789abcdef".repeat(4);
        assert!(Access::new(Ipv4Addr::LOCALHOST, None).is_ok());
        for addr in [Ipv4Addr::UNSPECIFIED, Ipv4Addr::new(192, 168, 1, 1)] {
            assert!(Access::new(addr, None).is_err());
            assert!(Access::new(addr, Some("short".into())).is_err());
            assert!(Access::new(addr, Some(format!("{secret}\n{secret}"))).is_err());
            assert!(Access::new(addr, Some(format!("{secret}\n"))).is_ok());
        }
    }

    #[test]
    fn bearer_auth_precedes_body_read_and_continue() -> Result<()> {
        let secret = "0123456789abcdef".repeat(4);
        let access = Access::new(Ipv4Addr::UNSPECIFIED, Some(format!("{secret}\n")))?;
        for header in [
            "",
            "Authorization: Bearer wrong\r\n",
            "Authorization: Basic wrong\r\n",
        ] {
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\n{header}Expect: 100-continue\r\nContent-Length: 128\r\n\r\n"
            );
            let mut out = vec![];
            assert!(read_request(req.as_bytes(), &mut out, &access)?.is_none());
            let error = String::from_utf8(out)?;
            assert!(error.starts_with("HTTP/1.1 401 Unauthorized\r\n"));
            assert!(error.contains("WWW-Authenticate: Bearer"));
            assert!(!error.contains("100 Continue"));
            assert!(!error.contains(&secret));
        }
        for path in [
            "/v1/models",
            "/metrics",
            "/version",
            "/tokenize",
            "/v1/tokenize",
            "/v1/completions",
            "/v1/chat/completions",
        ] {
            let req = format!("GET {path}?api_key={secret} HTTP/1.1\r\n\r\n");
            assert!(read_request(req.as_bytes(), &mut vec![], &access)?.is_none());
        }
        let req = format!("GET /v1/models HTTP/1.1\r\naUtHoRiZaTiOn: bearer {secret}\r\n\r\n");
        assert!(read_request(req.as_bytes(), &mut vec![], &access)?.is_some());
        let dup = format!(
            "GET /v1/models HTTP/1.1\r\nAuthorization: Bearer {secret}\r\nAuthorization: Bearer wrong\r\n\r\n"
        );
        assert!(read_request(dup.as_bytes(), &mut vec![], &access).is_err());
        assert!(
            read_request(&b"GET /health HTTP/1.1\r\n\r\n"[..], &mut vec![], &access)?.is_some()
        );
        assert!(
            read_request(&b"POST /health HTTP/1.1\r\n\r\n"[..], &mut vec![], &access)?.is_none()
        );
        Ok(())
    }

    #[test]
    fn filtering_on_both_completion_routes() {
        for chat in [true, false] {
            for value in [
                json!({"temperature":0.7,"top_k":40,"top_p":0.9,"seed":-5,"stream":true}),
                json!({"temperature":2,"top_p":0}),
                json!({"temperature":1,"top_k":262144}),
                json!({"temperature":1,"top_k":-1}),
                json!({"temperature":0,"top_k":1,"top_p":0.25}),
                json!({"top_k":0,"top_p":1}),
            ] {
                let req: Request = serde_json::from_value(value).unwrap();
                req.validate_options(chat).unwrap();
            }
        }
        assert!(serde_json::from_value::<Request>(json!({"top_k":2.5})).is_err());
    }

    #[test]
    fn temperatures_supported_on_both_completion_routes() {
        for chat in [false, true] {
            for value in [
                json!({}),
                json!({"temperature":0}),
                json!({"temperature":0.7,
                "seed":-5, "stream":true, "top_p":1, "min_tokens":400, "ignore_eos":true,
                "chat_template_kwargs":{"enable_thinking":true}}),
                json!({"temperature":2.0,"n":1}),
            ] {
                let req: Request = serde_json::from_value(value).unwrap();
                assert!(req.validate_options(chat).is_ok());
            }
            for (value, field) in [
                (json!({"temperature":-0.01}), "temperature"),
                (json!({"temperature":2.01}), "temperature"),
                (json!({"temperature":0.7,"n":2}), "n=1"),
                (json!({"temperature":0.7,"top_p":-0.1}), "top_p"),
                (json!({"temperature":0.7,"top_k":262145}), "top_k"),
                (json!({"top_p":1.01}), "top_p"),
                (json!({"top_k":-2}), "top_k"),
            ] {
                let req: Request = serde_json::from_value(value).unwrap();
                assert!(
                    req.validate_options(chat)
                        .unwrap_err()
                        .to_string()
                        .contains(field)
                );
            }
        }
        assert!(serde_json::from_value::<Request>(json!({"seed":0.5})).is_err());
    }

    #[test]
    fn streaming_accepts_function_tools_but_not_prompt_scoring() {
        let req: Request = serde_json::from_value(json!({
            "stream":true, "tool_choice":"auto",
            "tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}]
        }))
        .unwrap();
        assert!(req.validate_options(true).is_ok());
        let score: Request = serde_json::from_value(json!({
            "stream":true, "prompt_logprobs":0
        }))
        .unwrap();
        assert!(score.validate_options(false).is_err());
    }

    #[test]
    fn stream_separates_reasoning_text_and_indexed_function_arguments() -> Result<()> {
        let mut bytes = Vec::new();
        let mut http = Http {
            out: &mut bytes,
            error_status: "400 Bad Request",
            streaming: true,
        };
        let mut reply = Reply::new(true, true, vec!["stop".into()]);
        let response = Completion::new(true);
        let mut sent = Default::default();
        for (id, piece) in [
            (34, b"".as_slice()),
            (1000, b"plan"),
            (35, b""),
            (1000, b"looking"),
            (9, b""),
            (1000, b"re"),
            (1000, b"ad"),
            (32, b""),
            (1000, b"{\"path\":\"stop\xc3"),
            (1000, b"\xa9\"}"),
            (9, b""),
            (1000, b"list"),
            (32, b""),
            (1000, b"{}"),
            (EOS, b""),
        ] {
            reply.push(id, piece, true);
            response.emit(&mut http, &reply, &mut sent)?;
        }
        assert_eq!(reply.finish(true)?, "tool_calls");
        response.emit(&mut http, &reply, &mut sent)?;
        assert!(!reply.stopped);
        let deltas: Vec<Value> = std::str::from_utf8(&bytes)?
            .lines()
            .filter_map(|s| s.strip_prefix("data: "))
            .map(|s| {
                let event: Value = serde_json::from_str(s).unwrap();
                assert_eq!(event["id"], response.id);
                assert_eq!(event["object"], "chat.completion.chunk");
                assert!(event["choices"][0]["finish_reason"].is_null());
                event["choices"][0]["delta"].clone()
            })
            .collect();
        assert_eq!(deltas.len(), 7);
        assert_eq!(deltas[0], json!({"reasoning_content":"plan"}));
        assert_eq!(deltas[1], json!({"content":"looking"}));
        for (i, event, name) in [(0, 2, "read"), (1, 5, "list")] {
            let header = &deltas[event]["tool_calls"][0];
            assert_eq!(header["index"], i);
            assert!(!header["id"].as_str().unwrap().is_empty());
            assert_eq!(header["type"], "function");
            assert_eq!(header["function"], json!({"name":name, "arguments":""}));
        }
        assert_ne!(
            deltas[2]["tool_calls"][0]["id"],
            deltas[5]["tool_calls"][0]["id"]
        );
        for (i, event, fragment) in [(0, 3, "{\"path\":\"stop"), (0, 4, "é\"}"), (1, 6, "{}")] {
            assert_eq!(
                deltas[event],
                json!({
                    "tool_calls":[{"index":i,"function":{"arguments":fragment}}]
                })
            );
        }
        Ok(())
    }

    #[test]
    fn empty_cache_salt_is_explicit_and_never_trimmed() {
        let parse = |value| serde_json::from_value::<Request>(value).unwrap().cache_salt;
        assert_eq!(parse(json!({})), None);
        assert_eq!(parse(json!({"cache_salt":""})).as_deref(), Some(""));
        assert_eq!(parse(json!({"cache_salt":" A "})).as_deref(), Some(" A "));
    }

    #[test]
    #[ignore = "set TEKKEN_JSON to NemoChonk Nano's tekken.json"]
    fn metrics_and_version_are_authenticated_read_only_routes() -> Result<()> {
        let path = env::var_os("TEKKEN_JSON").context("set TEKKEN_JSON")?;
        let tok = Tekken::load(std::path::Path::new(&path))?;
        let (queue, rx) = scheduler::queue_for(3);
        let key = "test-key".repeat(8);
        let access = Access::new(Ipv4Addr::LOCALHOST, Some(key.clone()))?;
        let get = |path: &str| -> Result<String> {
            let mut out = vec![];
            let req = format!("GET {path} HTTP/1.1\r\nAuthorization: Bearer {key}\r\n\r\n");
            let request = read_request(req.as_bytes(), &mut out, &access)?.unwrap();
            handle(&tok, &queue, Ok(request), &mut out, || Ok(()))?;
            let text = String::from_utf8(out)?;
            assert!(!text.contains(&key));
            assert!(text.starts_with("HTTP/1.1 200 OK\r\n"));
            let (headers, body) = text.split_once("\r\n\r\n").unwrap();
            assert!(headers.contains(&format!("Content-Length: {}", body.len())));
            Ok(text)
        };
        let text = get("/metrics")?;
        assert!(text.contains("Content-Type: text/plain; version=0.0.4; charset=utf-8"));
        assert!(text.contains("\nnosia_sessions 3\n"));
        assert!(text.contains("\nvllm:time_to_first_token_seconds_bucket{le=\"+Inf\"} 0\n"));
        assert!(text.contains(&format!("kv_cache_size_tokens=\"{}\"", 3 * CONTEXT)));
        assert_eq!(
            text.contains("kv_cache_memory_bytes="),
            cfg!(feature = "long-context")
        );
        assert!(text.ends_with('\n'));
        assert_eq!(text, get("/metrics")?);
        let version = get("/version")?;
        let info: Value = serde_json::from_str(version.split_once("\r\n\r\n").unwrap().1)?;
        assert_eq!(info["engine"], "nosia-nano");
        assert_eq!(
            info["version"],
            concat!("Nosia Nano ", env!("CARGO_PKG_VERSION"))
        );
        assert!(rx.try_recv().is_err());
        Ok(())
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
                decoding: Decoding::default(),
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
