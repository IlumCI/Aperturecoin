#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or https://opensource.org/license/mit/.
"""A read-only explorer for an ApertureCoin node.

One file, no dependencies, and nothing that can change the chain: it serves a
small page and proxies a whitelist of read-only RPCs. It needs the node's RPC
credentials and it never calls anything that spends, signs or mines.

    aperture-explorer.py --url http://127.0.0.1:19543 --cookie ~/.aperture/regtest/.cookie

Then open http://127.0.0.1:8402/. The page shows the chain's tip, the latest
blocks, and the research registry - the rounds committed and settled, and the
evaluators registered with their bonds - which is the part a plain block
explorer cannot show.

The RPC whitelist is the whole interface: getblockchaininfo, getblockheader,
getblock, getresearchstate, getmininginfo, getpeerinfo, getmempoolinfo and
uptime. Anything else is refused before it reaches the node.
"""

import argparse
import base64
import json
import os
import sys
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

#: The only RPCs the explorer may call.
WHITELIST = ("getblockchaininfo", "getblockheader", "getblock", "getresearchstate",
             "getmininginfo", "getmempoolinfo", "getpeerinfo", "uptime")


class Rpc:
    def __init__(self, url, user=None, password=None, cookie=None):
        # The URL may carry the credentials, as the node's own does.
        parts = urllib.parse.urlsplit(url)
        if parts.username:
            user, password = parts.username, parts.password
            url = urllib.parse.urlunsplit((parts.scheme, parts.netloc.split("@")[-1], parts.path, "", ""))
        self.url = url
        self.user = user
        self.password = password
        # The cookie is read per request, not here: the node writes it at
        # startup and rotates it on every restart, and the explorer must
        # survive both (it is a long-running service beside the node).
        self.cookie = os.path.expanduser(cookie) if cookie else None
        self.seq = 0

    def __call__(self, method, *params):
        if method not in WHITELIST:
            raise RuntimeError("the explorer does not call %s" % method)
        self.seq += 1
        body = json.dumps({"jsonrpc": "1.0", "id": self.seq, "method": method, "params": list(params)}).encode()
        request = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        user, password = self.user, self.password
        if self.cookie:
            with open(self.cookie, encoding="utf-8") as f:
                user, password = f.read().strip().split(":")
        if user is not None:
            auth = base64.b64encode(("%s:%s" % (user, password)).encode()).decode()
            request.add_header("Authorization", "Basic " + auth)
        with urllib.request.urlopen(request, timeout=30) as response:
            answer = json.loads(response.read())
        if answer.get("error"):
            raise RuntimeError("%s: %s" % (method, answer["error"].get("message", answer["error"])))
        return answer["result"]


def state(rpc):
    """Everything the page shows, in one object."""
    info = rpc("getblockchaininfo")
    research = rpc("getresearchstate")
    mempool = rpc("getmempoolinfo")
    peers = rpc("getpeerinfo")
    return {
        "chain": info["chain"],
        "blocks": info["blocks"],
        "bestblockhash": info["bestblockhash"],
        "difficulty": info["difficulty"],
        "headers": info["headers"],
        "mediantime": info["mediantime"],
        "verificationprogress": info["verificationprogress"],
        "mempool_transactions": mempool["size"],
        "peers": len(peers),
        "uptime": rpc("uptime"),
        "research": research,
    }


def block(rpc, blockhash):
    header = rpc("getblockheader", blockhash)
    full = rpc("getblock", blockhash, 1)
    return {"header": header, "transactions": full["tx"], "height": full["height"], "time": full["time"]}


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>ApertureCoin explorer</title>
<style>
 body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 70rem; background: #0d1117; color: #c9d1d9; }
 h1, h2 { color: #e6edf3; font-weight: 600; }
 .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 1rem 1.25rem; margin: 1rem 0; }
 table { border-collapse: collapse; width: 100%; }
 th, td { text-align: left; padding: .3rem .5rem; border-bottom: 1px solid #21262d; font-size: .9rem; }
 th { color: #8b949e; font-weight: 500; }
 code, .mono { font-family: ui-monospace, monospace; font-size: .85rem; }
 .dim { color: #8b949e; }
 .tag { display: inline-block; padding: .1rem .5rem; border-radius: 99px; font-size: .75rem; background: #1f6feb33; color: #58a6ff; }
 .ok { background: #23863633; color: #3fb950; }
 .warn { background: #9e6a0333; color: #d29922; }
 a { color: #58a6ff; }
</style></head>
<body>
<h1>ApertureCoin</h1>
<div id="root" class="dim">loading…</div>
<script>
const root = document.getElementById('root');
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) { if (k === 'class') e.className = v; else e.setAttribute(k, v); }
  for (const kid of kids) e.append(kid && kid.nodeType ? kid : document.createTextNode(String(kid ?? '')));
  return e;
}
function card(...kids) { return el('div', { class: 'card' }, ...kids); }
function table(headers, rows) {
  return el('table', {}, el('tr', {}, ...headers.map(h => el('th', {}, h))),
            ...rows.map(r => el('tr', {}, ...r.map(c => el('td', {}, c)))));
}
function short(h) { return h ? h.slice(0, 16) + '…' : ''; }
async function load() {
  const s = await (await fetch('api/state')).json();
  root.className = '';
  // The node may not be there yet (or may be restarting): the API says so in
  // an error object, and the page shows it rather than crashing on the
  // missing fields.
  if (s.error) {
    root.replaceChildren(card(el('h2', {}, 'The node is not answering'), el('p', { class: 'dim' }, s.error)));
    return;
  }
  const r = s.research;
  root.replaceChildren(
    card(el('h2', {}, 'Chain'),
      table(['field', 'value'], [
        ['chain', s.chain], ['height', s.blocks], ['best block', el('span', { class: 'mono' }, s.bestblockhash)],
        ['difficulty', s.difficulty], ['mempool', s.mempool_transactions + ' txs'], ['peers', s.peers],
        ['uptime', Math.floor(s.uptime) + ' s'], ['verification', (s.verificationprogress * 100).toFixed(4) + '%'],
      ])),
    card(el('h2', {}, 'Research rounds'),
      el('p', { class: 'dim' }, r.rounds.length ? '' : 'No round has been committed yet.'),
      r.rounds.length ? table(['round', 'commit height', 'plan', 'result', 'dispute'],
        r.rounds.map(x => [x.round, x.commit_height ?? '–', short(x.inputs_commitment),
                           x.result ? short(x.result) : el('span', { class: 'tag' }, 'unsettled'),
                           x.disputed ? el('span', { class: 'tag warn' }, 'disputed') : '']))
        : ''),
    card(el('h2', {}, 'Evaluators'),
      el('p', { class: 'dim' }, r.evaluators.length ? '' : 'No evaluator is registered yet.'),
      r.evaluators.length ? table(['key', 'bond', 'value', 'classes', 'since'],
        r.evaluators.map(e => [el('span', { class: 'mono' }, short(e.key)), el('span', { class: 'mono' }, short(e.bond)),
                               (e.value / 1e8) + ' SCI', e.classes, e.height])) : ''),
    card(el('h2', {}, 'Settlements'),
      el('p', { class: 'dim' }, r.families.length ? '' : 'Nothing has settled yet.'),
      ...r.families.map(f => table(['family', 'round', 'score (Q16)', 'result'],
        f.settlements.map(x => [f.family, x.round, x.score_q16, el('span', { class: 'mono' }, short(x.result))]))))
  );
}
load().catch(e => { root.textContent = 'error: ' + e; });
</script>
</body></html>
"""


class Handler(BaseHTTPRequestHandler):
    rpc = None

    def log_message(self, fmt, *args):
        sys.stderr.write("explorer: " + (fmt % args) + "\n")

    def _send(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self._send(200, json.dumps(state(self.rpc), default=str).encode(), "application/json")
            elif self.path.startswith("/api/block/"):
                hashed = self.path[len("/api/block/"):]
                self._send(200, json.dumps(block(self.rpc, hashed), default=str).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")
        except Exception as e:  # the node's error, or a bad path
            self._send(500, json.dumps({"error": str(e)}).encode(), "application/json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:19543", help="the node's RPC URL")
    ap.add_argument("--user")
    ap.add_argument("--password")
    ap.add_argument("--cookie", help="the node's RPC cookie file")
    ap.add_argument("--port", type=int, default=8402, help="the port to serve on")
    ap.add_argument("--host", default="127.0.0.1", help="the address to serve on")
    args = ap.parse_args()
    Handler.rpc = Rpc(args.url, args.user, args.password, args.cookie)
    server = HTTPServer((args.host, args.port), Handler)
    # The bound port is printed, so a caller (a test, a launcher) can pass 0
    # and learn the port it got.
    print("explorer on http://%s:%d/ (read-only)" % (args.host, server.server_address[1]), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
