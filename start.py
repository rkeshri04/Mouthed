"""Opens Mouthed in your browser. Run it with:  python3 start.py   (Ctrl+C stops it)"""
import asyncio, functools, http.server, json, os, tempfile, threading, webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
PORT = 8765
MAX_BODY = 64 * 1024
SCHEMA = {"type": "object", "properties": {"sentences": {"type": "array", "items": {"type": "string"}}}, "required": ["sentences"], "additionalProperties": False}

def load_env(path):
    """Reads KEY=value lines. Variables already set in the shell win."""
    if not os.path.exists(path): return
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            name, eq, value = line.strip().removeprefix("export ").partition("=")
            name, value = name.strip(), value.strip()
            if not eq or name.startswith("#"): continue
            if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'": value = value[1:-1]
            if value and not os.environ.get(name): os.environ[name] = value

load_env(os.path.join(ROOT, ".env"))
MODEL = os.environ.get("CLAUDE_MODEL") or "claude-opus-5-6"
VIA = (os.environ.get("CLAUDE_VIA") or "api").strip().lower()
WAIT = 20 if VIA == "claude-code" else 9  # seconds before the page keeps the reader's own line; Claude Code takes a few to start

def failed(code, message): return {"bad_key": 401, "rate_limited": 429, "timeout": 504}.get(code, 502), {"code": code, "message": message}

def connect_api():
    """Uses ANTHROPIC_API_KEY. Returns (function that asks Claude or None, status to print)."""
    if not os.environ.get("ANTHROPIC_API_KEY"): return None, "off (no ANTHROPIC_API_KEY in .env), using the built-in reader alone"
    try: import anthropic
    except ImportError: return None, "off, run this first:  python3 -m pip install anthropic"
    # No retries: the page would have stopped waiting, so the answer would be paid for and thrown away.
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], timeout=float(WAIT), max_retries=0)

    def ask(prompt):
        try:
            r = client.beta.messages.create(
                model=MODEL, max_tokens=4000, messages=[{"role": "user", "content": prompt}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default")  # if the model declines, another one answers
            if r.stop_reason != "end_turn": return failed("no_answer", f"Claude stopped early: {r.stop_reason}")
            return 200, json.loads("".join(b.text for b in r.content if b.type == "text"))
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError): return failed("bad_key", "Claude didn\u2019t accept the API key. Check .env, then run start.py again.")
        except anthropic.RateLimitError as e: return failed("rate_limited", e.message)
        except anthropic.APIStatusError as e: return failed("rate_limited" if e.status_code == 529 else "api_error", e.message)
        except anthropic.APITimeoutError: return failed("timeout", "Claude took too long")
        except anthropic.APIConnectionError as e: return failed("unreachable", e.message)
        except ValueError: return failed("no_answer", "Claude's answer was not valid JSON")
    return ask, f"on ({MODEL}, billed to your API key)"

def connect_claude_code():
    """Uses this computer's own Claude Code sign-in, through the Claude Agent SDK. Mouthed never sees the sign-in itself."""
    try: import claude_agent_sdk as sdk
    except ImportError: return None, "off, run this first (needs Python 3.10 or later):  python3 -m pip install claude-agent-sdk"
    # Claude Code prefers these over its own sign-in, which would bill a key instead of the plan.
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY"): os.environ.pop(name, None)
    options = sdk.ClaudeAgentOptions(
        model=MODEL, effort="low", system_prompt="You correct a lip reader's guesses.", output_format={"type": "json_schema", "schema": SCHEMA},
        tools=[], setting_sources=[], strict_mcp_config=True,  # text in, text out: no files, commands, plugins or connectors
        cwd=tempfile.gettempdir(), extra_args={"no-session-persistence": None})  # conversations are not saved to disk

    async def run(prompt):
        error = answer = None
        try:
            async for m in sdk.query(prompt=prompt, options=options):
                if isinstance(m, sdk.AssistantMessage) and m.error: error = m.error
                if isinstance(m, sdk.ResultMessage):
                    if not m.is_error and m.structured_output: answer = m.structured_output
                    elif m.api_error_status in (429, 529): error = "rate_limit"
        except sdk.ClaudeSDKError as e:
            if not error: return failed("api_error", str(e))
        if answer: return 200, answer
        if error == "authentication_failed": return failed("bad_key", "Claude Code isn\u2019t signed in. Run  claude auth login  in a terminal, then run start.py again.")
        if error in ("rate_limit", "billing_error"): return failed("rate_limited", "Your Claude plan's usage limit was reached, or Claude is busy")
        return failed("no_answer", f"Claude Code gave no answer ({error or 'no reason given'})")

    def ask(prompt):
        try: return asyncio.run(asyncio.wait_for(run(prompt), WAIT))
        except asyncio.TimeoutError: return failed("timeout", "Claude Code took too long")
    return ask, f"on ({MODEL}, through Claude Code, using your Claude plan)"

CONNECT = {"api": connect_api, "claude-code": connect_claude_code}
ask_claude, claude_status = CONNECT[VIA]() if VIA in CONNECT else (None, f"off, CLAUDE_VIA must be api or claude-code, not {VIA}")

class Page(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".js": "text/javascript", ".json": "application/json", ".mp4": "video/mp4"}
    def log_message(self, *a): pass

    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try: self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError): pass  # the page stopped waiting

    def do_GET(self):
        if self.path == "/api/claude": return self.reply(200, {"on": ask_claude is not None, "wait": WAIT * 1000})
        super().do_GET()

    def do_POST(self):
        self.close_connection = True
        if self.path != "/api/claude": return self.reply(404, {"code": "not_found"})
        # Only this page may spend the key, not other websites open in the browser.
        hosts = (f"localhost:{PORT}", f"127.0.0.1:{PORT}")
        if self.headers.get("Host") not in hosts or self.headers.get("Origin") not in [f"http://{h}" for h in hosts]:
            return self.reply(403, {"code": "forbidden"})
        if ask_claude is None: return self.reply(503, {"code": "off"})
        try:
            size = int(self.headers.get("Content-Length", ""))
            if not 0 < size <= MAX_BODY: raise ValueError
            prompt = json.loads(self.rfile.read(size))["prompt"]
            if not isinstance(prompt, str) or not prompt.strip(): raise ValueError
        except (ValueError, KeyError, TypeError): return self.reply(400, {"code": "bad_request"})
        status, body = ask_claude(prompt)
        if status != 200: print("Claude:", body["message"])
        self.reply(status, body)

if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), functools.partial(Page, directory=os.path.join(ROOT, "page")))  # this computer only
    url = f"http://localhost:{PORT}/"
    print("Mouthed is running at", url, "\nClaude is", claude_status, "\nKeep this window open. Press Ctrl+C to stop.")
    threading.Timer(0.5, webbrowser.open, [url]).start()
    try: server.serve_forever()
    except KeyboardInterrupt: pass
