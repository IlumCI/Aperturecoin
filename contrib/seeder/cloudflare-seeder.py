#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Publish reachable ApertureCoin peers as DNS A records (a DNS seed).

A conventional seeder (sipa/bitcoin-seeder) is a crawler plus an authoritative
DNS server: it needs a host with a public UDP/TCP 53. ApertureCoin's launch
infrastructure has no such host (the Pi is behind a third-party TCP relay), but
Cloudflare is already authoritative for aperture.institute. This script keeps
the crawler on the Pi and lets Cloudflare serve the answer:

    dnsseed.aperture.institute.  60  IN  A  <reachable peer>

Every run:
  1. collects candidate peers - the bootstrap hosts, the local node's address
     manager (getnodeaddresses) and its connected peers (getpeerinfo);
  2. keeps only candidates on the default P2P port (an A record cannot carry
     a port) whose IP is public and accepts a TCP connection;
  3. reconciles the A records at --name with that set through the Cloudflare
     API, touching only records it created (comment "aperture-seeder").

The result is what a DNS seed is for: a client resolves --name and gets the
addresses of nodes it can connect to on the default port. It is not a
per-query filtered seeder; Cloudflare serves the whole set with one TTL.

The token needs Zone:DNS:Edit on the zone (and Zone:Read to resolve
--zone-name). Keep it in a file readable only by the user running this
(mode 600), never in the repository.

    aperture-seeder.py --once --zone-name=aperture.institute \\
        --token-file=/etc/aperture/cloudflare.token \\
        --name=dnsseed.aperture.institute --bootstrap=tools.moi

Without arguments it needs a running node: pre-genesis (no RPC) and with no
reachable bootstrap it publishes nothing and removes its stale records.
"""

import argparse
import base64
import ipaddress
import json
import socket
import sys
import time
import urllib.error
import urllib.request

DEFAULT_PORT = 9433
API = "https://api.cloudflare.com/client/v4"
COMMENT = "aperture-seeder"


def log(msg):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def cf(token, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method,
                                 headers={"Authorization": f"Bearer {token}",
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            out = json.load(r)
    except urllib.error.HTTPError as e:
        out = json.load(e)
    if not out.get("success"):
        raise RuntimeError(f"Cloudflare API {method} {path}: {out.get('errors')}")
    return out.get("result")


def zone_id(token, zone_id, zone_name):
    if zone_id:
        return zone_id
    zones = cf(token, "GET", f"/zones?name={zone_name}")
    for z in zones or []:
        if z["name"] == zone_name:
            return z["id"]
    raise RuntimeError(f"zone {zone_name} not found (or the token cannot read it)")


def rpc(url, cookie, method, params=()):
    body = json.dumps({"jsonrpc": "1.0", "id": method, "method": method,
                       "params": list(params)}).encode()
    auth = base64.b64encode(cookie.encode()).decode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Basic {auth}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        out = json.load(r)
    if out.get("error"):
        raise RuntimeError(f"{method}: {out['error']}")
    return out["result"]


def read_cookie(path):
    try:
        with open(path, encoding="utf8") as f:
            return f.read().strip()
    except OSError:
        return None


def is_public(ip):
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return a.version == 4 and a.is_global


def resolve(host, port):
    try:
        return {i[4][0] for i in socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)}
    except OSError as e:
        log(f"cannot resolve {host}: {e}")
        return set()


def reachable(ip, port, timeout):
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def candidates(args):
    seen = set()
    for host in args.bootstrap:
        seen |= resolve(host, args.port)
    cookie = read_cookie(args.rpc_cookie)
    if cookie is None:
        log(f"no RPC cookie at {args.rpc_cookie} (node not running yet); bootstrap only")
        return seen
    try:
        for a in rpc(args.rpc_url, cookie, "getnodeaddresses", [1000]) or []:
            if int(a.get("port", 0)) == args.port:
                seen.add(a["address"])
        for p in rpc(args.rpc_url, cookie, "getpeerinfo") or []:
            host, _, port = str(p.get("addr", "")).rpartition(":")
            if port == str(args.port):
                seen.add(host.strip("[]"))
    except Exception as e:  # noqa: BLE001 - the node may be starting or have no RPC yet
        log(f"RPC crawl skipped: {e}")
    return seen


def reconcile(token, zone, name, desired, ttl, max_records, dry_run):
    desired = sorted(desired)[:max_records]
    existing = cf(token, "GET", f"/zones/{zone}/dns_records?type=A&name={name}&per_page=100") or []
    managed = {r["content"]: r for r in existing if (r.get("comment") or "") == COMMENT}
    for ip, r in managed.items():
        if ip not in desired:
            log(f"delete A {name} -> {ip}")
            if not dry_run:
                cf(token, "DELETE", f"/zones/{zone}/dns_records/{r['id']}")
    for ip in desired:
        r = managed.get(ip)
        if r is None:
            log(f"create A {name} -> {ip}")
            if not dry_run:
                cf(token, "POST", f"/zones/{zone}/dns_records",
                   {"type": "A", "name": name, "content": ip, "ttl": ttl,
                    "proxied": False, "comment": COMMENT})
        elif r["ttl"] != ttl:
            log(f"update A {name} -> {ip} (ttl {r['ttl']} -> {ttl})")
            if not dry_run:
                cf(token, "PUT", f"/zones/{zone}/dns_records/{r['id']}",
                   {"type": "A", "name": name, "content": ip, "ttl": ttl,
                    "proxied": False, "comment": COMMENT})
    if not desired:
        log(f"no reachable peers; {name} has no addresses")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--token-file", required=True)
    ap.add_argument("--zone-id")
    ap.add_argument("--zone-name", default="aperture.institute")
    ap.add_argument("--name", default="dnsseed.aperture.institute")
    ap.add_argument("--rpc-url", default="http://127.0.0.1:9432")
    ap.add_argument("--rpc-cookie", default="/var/lib/aperture/.cookie")
    ap.add_argument("--bootstrap", action="append", default=[], metavar="HOST",
                    help="always-considered peer host (repeatable), e.g. tools.moi")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--ttl", type=int, default=60)
    ap.add_argument("--max-records", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=3.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--once", action="store_true", help="accepted for symmetry with the timer")
    args = ap.parse_args()

    with open(args.token_file, encoding="utf8") as f:
        token = f.read().strip()
    zone = zone_id(token, args.zone_id, args.zone_name)
    cand = {ip for ip in candidates(args) if is_public(ip)}
    log(f"candidates: {', '.join(sorted(cand)) or 'none'}")
    healthy = {ip for ip in cand if reachable(ip, args.port, args.timeout)}
    log(f"reachable on port {args.port}: {', '.join(sorted(healthy)) or 'none'}")
    reconcile(token, zone, args.name, healthy, args.ttl, args.max_records, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
