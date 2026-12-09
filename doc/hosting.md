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
| `apertured` (the full node) | the Pi | it validates, it serves blocks and it holds the chain |
| the explorer (`contrib/aperture-explorer`) | the Pi | it reads the node's RPC over loopback |
| `cloudflared` (the tunnel) | the Pi | the only inbound path, and it is outbound-initiated |
| DNS, the site, the tunnel's edge | Cloudflare | nothing has to be reachable on a home IP |
| arm64 builds, releases | GitHub Actions | the Pi does not compile the node |
| a database | none for the chain; Supabase only for web content | the chain is the source of truth |

Can the Pi be the primary node?
-------------------------------

Yes, with the numbers in `doc/pouw-v3.md` in mind:

- **CPU.** The Pi's Cortex-A72 runs the profile's scalar kernel (the ticket
  kernel has AVX-512 and scalar paths, no NEON path yet), so it is a slow
  validator: expect roughly a third to a half of a laptop's throughput. At
  9-29 ms per token for 100M-500M students on a laptop, the Pi validates a
  small epoch comfortably inside the 120 s block and a large one slowly.
- **Memory.** The student's file is mapped, not copied (`src/model/apm.cpp`),
  so the weights can live on disk. 4 GB is workable for a small epoch, 8 GB
  is comfortable.
- **Disk.** The chain, the model and the corpus go on an SSD, never the SD
  card.
- **The build.** Do not compile on the Pi: `make -j2` of this tree would take
  hours, and it would compete with everything else the machine runs. The
  `linux-arm64` job in `.github/workflows/ci.yml` builds on a native arm64
  runner and uploads `apertured-linux-arm64` - install that artifact.
  (Cross-compiling from the x86 build machine works in principle, but needs
  aarch64 Boost and OpenSSL to be built for the target first, which CI's
  apt packages provide for free.)

The one thing Cloudflare cannot do
---------------------------------

**The P2P port (9433) is not HTTP.** The tunnel carries the explorer and the
RPC proxy; a node that should accept inbound peers needs a real port forward
on the router, or a VPS as a seed. A node behind the tunnel alone is an
outbound-only peer, which works but does not help the network's connectivity.

The DNS record
--------------

The tunnel is `aperture-pi`, id `2ba318a3-a378-4249-9a6e-f972567a39c9`.

In the `aperture.institute` zone on Cloudflare, add:

```
explorer    CNAME    2ba318a3-a378-4249-9a6e-f972567a39c9.cfargotunnel.com    Proxied
```

There is also a stray record to delete: an earlier `cloudflared` login on the
build machine was authorized for `euroswarms.eu`, so a route attempt created
`explorer.aperture.institute.euroswarms.eu`. It is unused and should be
removed.

The tunnel's token (for the Pi) is in `~/.cloudflared/aperture-pi.token` on the
build machine. It is a secret: copy it to the Pi, never commit it, never paste
it into a chat or an issue.

The Pi
------

Install the arm64 build of `apertured` (from the release artifacts), the
explorer (one Python file, no dependencies beyond the standard library), and
`cloudflared`. Then:

`/etc/systemd/system/apertured.service`

```
[Unit]
Description=ApertureCoin node
After=network-online.target

[Service]
User=aperture
ExecStart=/usr/local/bin/apertured -datadir=/var/lib/aperture -powv3model=/var/lib/aperture/epoch/student.apm -powv3corpus=/var/lib/aperture/epoch/corpus.bin
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

`/etc/systemd/system/aperture-explorer.service`

```
[Unit]
Description=ApertureCoin explorer
After=apertured.service

[Service]
User=aperture
ExecStart=/usr/local/bin/aperture-explorer.py --url http://127.0.0.1:9432 --cookie /var/lib/aperture/.cookie --host 127.0.0.1 --port 8402
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

`/etc/systemd/system/cloudflared.service`

```
[Unit]
Description=Cloudflare tunnel
After=network-online.target

[Service]
User=cloudflared
ExecStart=/usr/bin/cloudflared tunnel --token-file /etc/cloudflared/aperture-pi.token run aperture-pi
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

The epoch's files
-----------------

The node reads the student and the corpus as local files (`-powv3model`,
`-powv3corpus`) and checks them against the chain's commitments, so the Pi
needs its own copy: the student (hundreds of MB at a small epoch) and the
corpus. Distributed by root, so any mirror is as good as another - serve them
from the Pi itself or a static host.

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
