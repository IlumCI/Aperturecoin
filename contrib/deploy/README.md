Deploying the node's services
=============================

The units and the tunnel configuration that run the ApertureCoin
infrastructure on the self-hosted machine (doc/hosting.md). They are copied
here so a rebuilt machine can be restored from this repository, but they are
installed by hand - there is no installer, on purpose: the machine also runs
other services, and a deployment that touched them would be a bug.

Installed on the Pi
-------------------

| File | Installed as |
|---|---|
| `aperture-cloudflared.service` | `/etc/systemd/system/aperture-cloudflared.service` |
| `aperture-explorer.service` | `/etc/systemd/system/aperture-explorer.service` |
| `apertured.service` | `/etc/systemd/system/apertured.service` |
| `aperture-wait-genesis.sh` | `/usr/local/bin/aperture-wait-genesis.sh` (mode 755) |
| `aperture-seed-tunnel.service` | `/etc/systemd/system/aperture-seed-tunnel.service` |
| `aperture.conf` | `/var/lib/aperture/aperture.conf` (owner `aperture`, mode 644) |
| `tunnel-config.yml` | `/etc/cloudflared/config.yml` |
| `../seeder/aperture-seeder.service`, `../seeder/aperture-seeder.timer` | `/etc/systemd/system/` (the DNS seed publisher; see `contrib/seeder/README.md`) |

The node binary is `/usr/local/bin/apertured` (arm64 bookworm cross-build of
tag `v1.0.0.0`, commit `90c10bff0`, with `-powv3nopanel`; SHA-256
`4a4be901362b78e9681d36ac02014ff7fea70a586da0b3b0a2351839b68f2b42`). The
previous binary is kept as `/usr/local/bin/apertured.pre-v1.0.0.0`; the
matching `aperture-cli` is installed too.

The seed's P2P reachability is separate from the Cloudflare tunnel: the Pi
holds a reverse SSH forward `tools.moi:20433 -> 127.0.0.1:9433`, and
`seed.aperture.institute` is a **DNS-only** CNAME to `tools.moi` (proxying
breaks P2P). Peers bootstrap with `-addnode=seed.aperture.institute:20433`.

Relay mode
----------

`/var/lib/aperture/aperture.conf` sets `powv3nopanel=1`. The Pi checks
structure, PoW, batch/corpus window and stage, but not the model's panel; it
logs a `WARNING` on every start and must not be presented as a validating
node. Miners and full nodes validate normally. The flag and the trust
caveat are in `doc/launch.md`; the post-launch fix is in
`doc/dial-c-research.md`.

Before genesis
--------------

Mainnet genesis is 2026-12-25 00:00 UTC (1798156800). Started earlier, the
node rejects it as "from the future" and exits. `apertured.service` runs
`aperture-wait-genesis.sh` as `ExecStartPre` with
`TimeoutStartSec=infinity`, so the unit stays `activating` until the
timestamp and then starts; it does not restart-loop. The script logs its
wait to the journal and polls every second during the last minute, so the
node starts promptly at genesis.

Unattended operation
--------------------

Checked on 2026-12-22 before the operator went offline:

- all four units are enabled under `multi-user.target`;
- every unit has `Restart=always`, `RestartSec=5` and
  `StartLimitIntervalSec=0`, so a crash or a missing network at boot is
  retried forever;
- the tunnel uses `BatchMode=yes`, `ConnectTimeout=15`,
  `ServerAliveInterval=30`, `ServerAliveCountMax=3`, `TCPKeepAlive=yes`
  and `ExitOnForwardFailure=yes`; when `tools.moi` dropped the connection
  earlier the same day, systemd reconnected automatically;
- the Cloudflare tunnel and explorer were restarted and verified externally
  (`https://explorer.aperture.institute/` returns 200);
- the relay path was verified end to end: a temporary loopback listener on
  the Pi's port 9433 was reachable from this machine through
  `seed.aperture.institute:20433` (DNS -> `tools.moi` relay -> Pi reverse
  SSH forward -> `127.0.0.1:9433`), then removed before genesis;
- NTP is synchronized (`systemd-timesyncd`), the disk has 14 GB free, and
  the epoch files under `/var/lib/aperture/epoch` are owned by `aperture`.

The tunnel's credentials are not here and never are: they are in
`/etc/cloudflared/<tunnel id>.json` on the machine, mode 600, copied from the
machine that created the tunnel.

The rules of this machine
-------------------------

- It runs production work of its owner's, in the owner's session. Nothing in
  the ApertureCoin setup stops, restarts or reconfigures anything that is not
  named `aperture-*` or `apertured`.
- No reboots, no upgrades of running packages, no touching the user's
  processes.
- The node and the explorer are *new* services; the tunnel is a *new* tunnel.
  They coexist with what is already there.
