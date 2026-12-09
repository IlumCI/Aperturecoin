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
| `apertured.service` | `/etc/systemd/system/apertured.service` (once the arm64 node exists) |
| `tunnel-config.yml` | `/etc/cloudflared/config.yml` |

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
