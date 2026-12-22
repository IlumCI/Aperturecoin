Hosting ApertureCoin
====================

The infrastructure is one small always-on machine (an RPi4b, self-hosted),
with Cloudflare in front of it for DNS and HTTP, GitHub Actions for builds,
and nothing else that has to be trusted. This document is the deployment; the
launch checklist (`doc/launch-checklist.md`) is the release.

What runs where
---------------

| Piece | Where | Why |
|---|---|---|
| `apertured` (the seed/relay node) | the Pi | relays blocks and serves the chain; in relay mode (`powv3nopanel=1`) it does not validate the epoch model |
| the seed's P2P relay | `tools.moi` | free third-party TCP relay; reverse SSH from the Pi, `seed.aperture.institute` CNAME |
| the explorer (`contrib/aperture-explorer`) | the Pi | it reads the node's RPC over loopback |
| `cloudflared` (the tunnel) | the Pi | the HTTP inbound path (explorer), outbound-initiated |
| DNS, the site, the tunnel's edge | Cloudflare | nothing has to be reachable on a home IP |
| arm64 builds, releases | GitHub Actions / bookworm cross-build | the Pi does not compile the node |
| a database | none for the chain; Supabase only for web content | the chain is the source of truth |

Can the Pi be the primary node?
-------------------------------

As a **relay/seed**, yes; as a **validating** node for the launch epoch, no:

- **The model does not fit.** The launch epoch is RexZar 3B (`.apm`
  4,213,310,464 bytes). On the Pi a block validation passed 3.2 GB anonymous
  memory with the forward still unfinished after ~73 minutes (measured
  2026-12-21, guard-killed at 3.2 GB), against a 120 s target. The laptop
  (15 GB) did not finish the mining path within 10 minutes either.
- **What the Pi runs instead.** `powv3nopanel=1` in
  `/var/lib/aperture/aperture.conf` skips the epoch model's forward pass and
  panel recomputation and relays blocks after the cheap checks (batch,
  corpus membership, window, stage, PoW, structure). The model is still
  mmap'd and verified at startup, but untouched: anon RSS measured ~2 MB,
  file-backed ~325 MB while loading. It logs a loud `WARNING` at startup
  every time. It is a seed that trusts the miner majority for the model
  check, not a validating node; see `doc/launch.md` and
  `doc/dial-c-research.md`.
- **Disk.** The chain, the model and the corpus go on an SSD, never the SD
  card; the Pi's root filesystem currently has ~14 GB free on a 29 GB card
  with the 4.2 GB model already on it.
- **The build.** Do not compile on the Pi: `make -j2` of this tree would take
  hours, and it would compete with everything else the machine runs. CI's
  `linux-arm64` job builds on a native arm64 runner, but its binary requires
  a newer glibc than bookworm's 2.36. The deployed binary is a bookworm
  cross-build of the signed `v1.0.0.0` tag (commit `90c10bff0`, including
  `-powv3nopanel`) in the `aperture-arm64-build` container:
  `aarch64-linux-gnu-g++` GCC 12 against `/work/depends/aarch64-linux-gnu`.
  Installed at `/usr/local/bin/apertured` (SHA-256
  `4a4be901362b78e9681d36ac02014ff7fea70a586da0b3b0a2351839b68f2b42`,
  version `v1.0.0.0-g90c10bff058788371e6e288c04ae1b15a67efd63`); the prior
  binary is kept as `apertured.pre-v1.0.0.0`.

The one thing Cloudflare cannot do
---------------------------------

**The P2P port (9433) is not HTTP.** The tunnel carries the explorer and the
RPC proxy; a node that should accept inbound peers needs a real port forward
on the router, or a relay/VPS. Router port forwarding was abandoned (the
gateway is a Technicolor with an SRP lockout the owner has no usable
credentials for), and `playit.gg` was abandoned (free tier UDP-only). The
launch uses a third-party TCP relay:

- the Pi runs `aperture-seed-tunnel.service`:
  `ssh -p 2222 -R 20433:127.0.0.1:9433 random@tools.moi`;
- `seed.aperture.institute` is a **DNS-only** CNAME to `tools.moi` (proxying
  breaks P2P; the A record resolves to 190.2.144.16);
- peers connect with `-addnode=seed.aperture.institute:20433`.

A raw TCP connection through the relay reached the Pi's P2P listener with
`inbound: true` (verified 2026-12-21). The relay is an external dependency:
if `tools.moi` goes down the seed is unreachable until SSH reconnects.

The DNS record
--------------

The tunnel is `aperture-pi`, id `2ba318a3-a378-4249-9a6e-f972567a39c9`.

In the `aperture.institute` zone on Cloudflare, add:

```
explorer    CNAME    2ba318a3-a378-4249-9a6e-f972567a39c9.cfargotunnel.com    Proxied
```

and the seed's record:

```
seed        CNAME    tools.moi                                                DNS only
```

`seed` must be DNS-only: a proxied record terminates TCP at Cloudflare's edge
and P2P never reaches the Pi. There is no seeder process on the Pi and no NS
delegation; `seed.aperture.institute:20433` is a bootstrap peer, not a DNS
seed.

There is also a stray record to delete: an earlier `cloudflared` login on the
build machine was authorized for `euroswarms.eu`, so a route attempt created
`explorer.aperture.institute.euroswarms.eu`. It is unused and should be
removed.

The tunnel's token (for the Pi) is in `~/.cloudflared/aperture-pi.token` on the
build machine. It is a secret: copy it to the Pi, never commit it, never paste
it into a chat or an issue.

The Pi
------

Install the arm64 bookworm build of `apertured` (built separately from the
x86_64 release tarball), the explorer (one Python file, no dependencies beyond
the standard library), and `cloudflared`. Then:

`/etc/systemd/system/apertured.service`

```
[Unit]
Description=ApertureCoin node
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
User=aperture
# Mainnet genesis is 2026-12-25 00:00 UTC (1798156800). Before that time the
# node rejects the genesis block as "from the future", so wait for it.
ExecStartPre=/usr/local/bin/aperture-wait-genesis.sh
TimeoutStartSec=infinity
ExecStart=/usr/local/bin/apertured -datadir=/var/lib/aperture -powv3model=/var/lib/aperture/epoch/student.apm -powv3corpus=/var/lib/aperture/epoch/corpus.bin
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

`/var/lib/aperture/aperture.conf`:

```
# relay/seed mode: skip the epoch model's forward pass and panel check
powv3nopanel=1
```

`/usr/local/bin/aperture-wait-genesis.sh`:

```bash
#!/bin/bash
GENESIS=1798156800   # 2026-12-25 00:00 UTC
echo "aperture-wait-genesis: now $(date -u +%FT%TZ) (epoch $(date +%s)); waiting for $GENESIS ($(date -u -d "@$GENESIS" +%FT%TZ))"
while :; do
    now=$(date +%s)
    if [ "$now" -ge "$GENESIS" ]; then
        break
    fi
    remaining=$((GENESIS - now))
    if [ "$remaining" -gt 300 ]; then
        sleep 60
    elif [ "$remaining" -gt 60 ]; then
        sleep 10
    else
        sleep 1
    fi
done
echo "aperture-wait-genesis: genesis time reached at $(date -u +%FT%TZ); starting node"
```

`/etc/systemd/system/aperture-seed-tunnel.service` (P2P reachability):

```
[Unit]
Description=ApertureCoin seed reachability tunnel
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
User=ilum
ExecStart=/usr/bin/ssh -p 2222 -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o TCPKeepAlive=yes -o ExitOnForwardFailure=yes -T -N -R 20433:127.0.0.1:9433 random@tools.moi
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

`/etc/systemd/system/aperture-explorer.service`

```
[Unit]
Description=ApertureCoin explorer
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
User=aperture
ExecStart=/usr/bin/python3 /usr/local/bin/aperture-explorer.py --url http://127.0.0.1:9432 --cookie /var/lib/aperture/.cookie --host 127.0.0.1 --port 8402
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

`/etc/systemd/system/aperture-cloudflared.service`

```
[Unit]
Description=ApertureCoin Cloudflare tunnel
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=/usr/bin/cloudflared --no-autoupdate --config /etc/cloudflared/config.yml tunnel run
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

The epoch's files
-----------------

The node reads the student and the corpus as local files (`-powv3model`,
`-powv3corpus`) and checks them against the chain's commitments, so the Pi
needs its own copy: the student (4,213,310,464 bytes at the launch epoch)
and the corpus. Distributed by root, so any mirror is as good as another -
serve them from the Pi itself or a static host. On the Pi they are in
`/var/lib/aperture/epoch/`.

Keys
----

The development fund's keys never live on the Pi. The Pi is infrastructure;
the wallet on it, if any, holds spending money only.

Backups
-------

What cannot be regenerated: the wallet (if the node holds one), the epoch's
student and corpus (they can be rebuilt from the teacher and the prompt set),
and the chain parameters of an announced epoch. Everything else is in the
chain and on GitHub.
