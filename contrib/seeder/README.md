ApertureCoin DNS seed publisher
===============================

What this is
------------

A DNS seed answers a node's startup lookup for a seed hostname with a list of
peers it can connect to. The classic implementation
([sipa/bitcoin-seeder](https://github.com/sipa/bitcoin-seeder)) is a crawler
plus an authoritative DNS server, so it needs a host with a public UDP/TCP 53.

This deployment has no such host: the only always-on machine is the Pi, and
it is reachable only through a third-party TCP relay on port 20433
(`seed.aperture.institute`, a DNS-only CNAME to `tools.moi`). Cloudflare is
already authoritative for `aperture.institute`, so the crawler stays on the
Pi and Cloudflare serves the answer:

```
Pi: aperture-seeder.timer (every 5 min)
      -> aperture-seeder.py
           crawl: bootstrap hosts + getnodeaddresses + getpeerinfo
           filter: public IPv4, port 9433, TCP connect succeeds
      -> Cloudflare API (A records at dnsseed.aperture.institute, TTL 60)
client: resolve dnsseed.aperture.institute -> connect to <ip>:9433
```

The script touches only the records it created (Cloudflare comment
`aperture-seeder`), so hand-made records at the same name survive.

The port limitation
-------------------

An `A` record carries no port, so a client connects to the default P2P port
(9433). The Pi is *not* reachable on 9433: the relay exposes only its
allocated port 20433 (tested 2026-12-22 - a reverse forward on 9433 binds but
incoming connections time out, and other ports are refused). Therefore:

- the launch bootstrap is still `-addnode=seed.aperture.institute:20433`;
- `dnsseed.aperture.institute` is empty at launch and starts returning
  addresses when nodes that accept inbound on 9433 exist;
- a future release can also hardcode the relay as a *fixed seed*
  (`vFixedSeeds` encodes IP:port) or add `dnsseed.aperture.institute` to
  `vSeeds`; neither is in the `v1.0.0.0` binaries.

Files
-----

| File | Installed as |
|---|---|
| `cloudflare-seeder.py` | `/usr/local/bin/aperture-seeder.py` (mode 755) |
| `aperture-seeder.service` | `/etc/systemd/system/aperture-seeder.service` |
| `aperture-seeder.timer` | `/etc/systemd/system/aperture-seeder.timer` |
| the Cloudflare token | `/etc/aperture/cloudflare.token` (owner `aperture`, mode 600) |

The token needs `Zone:Read` and `Zone:DNS:Edit` on `aperture.institute`. It is
a secret: never commit it, and never paste it into a chat or an issue.

Manual run (what the timer runs):

```
sudo -u aperture /usr/bin/python3 /usr/local/bin/aperture-seeder.py --once \
    --zone-name=aperture.institute \
    --token-file=/etc/aperture/cloudflare.token \
    --name=dnsseed.aperture.institute \
    --bootstrap=tools.moi
```

`--dry-run` prints the creates/deletes without calling the write API.

Checking it
-----------

```
dig +short dnsseed.aperture.institute @1.1.1.1
```

Before genesis (or whenever no peer is reachable on 9433) the answer is
empty, which is the honest answer: a seeder must not hand out addresses that
do not accept connections.

Limits
------

- IPv4 `A` records only; the relay is IPv4-only.
- No per-query filtering or subnet weighting; Cloudflare returns the whole
  set with one TTL.
- Reachability is a TCP connect from the Pi, so a peer behind NAT is never
  published.
