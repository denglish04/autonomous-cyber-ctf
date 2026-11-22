#!/usr/bin/env python3
"""SDN / edge / IoT topology modeled on the paper's Fig. 1.

  Control plane : OpenFlow controller (os-ken/Ryu) + defender PPO agent running beside it, not a Mininet node
  Data plane    : 3 core OpenFlow switches -> edge servers + honeypots -> access points -> IoT
  Attacker      : enters through an access point (--entry ap) or an edge segment (--entry edge)

Usage
  python3 topology_iot_sdn.py --draw topology.png            # poster figure (matplotlib only)
  sudo python3 topology_iot_sdn.py --entry ap                # needs a controller on 127.0.0.1:6653
  sudo python3 topology_iot_sdn.py --ctrl standalone         # no controller needed (chain topology, no loops)
  sudo python3 topology_iot_sdn.py --ctrl ovs --no-cli       # built-in OVS test controller
"""
import argparse
from functools import partial

# ---- topology spec: single source of truth for both Mininet and the drawing ----
CORE = {"s1": 1, "s2": 2, "s3": 3}  # switch name -> dpid
CORE_LINKS = [("s1", "s2"), ("s2", "s3")]
EDGE_SERVERS = {"es1": ("s1", "10.0.0.1"), "es2": ("s2", "10.0.0.2"), "es3": ("s3", "10.0.0.3")}
HONEYPOTS = {"hp1": ("s1", "10.0.0.11"), "hp2": ("s2", "10.0.0.12"), "hp3": ("s3", "10.0.0.13")}
APS = {"ap1": ("s1", 11), "ap2": ("s1", 12), "ap3": ("s2", 13), "ap4": ("s3", 14), "ap5": ("s3", 15)}
IOT = [  # (host, access point, device kind)
    ("iot1", "ap1", "phone"), ("iot2", "ap1", "laptop"),
    ("iot3", "ap2", "watch"), ("iot4", "ap2", "camera"),
    ("iot5", "ap3", "car"), ("iot6", "ap3", "car"),
    ("iot7", "ap4", "phone"), ("iot8", "ap4", "phone"),
    ("iot9", "ap5", "laptop"), ("iot10", "ap5", "camera"),
]
ATTACKER = {"name": "atk", "ip": "10.0.9.1", "entry": {"ap": "ap5", "edge": "s3"}}


def build_net(entry, ctrl_mode, ctrl_ip, ctrl_port):
    # Imported here so --draw works on machines without Mininet (e.g. macOS)
    from mininet.net import Mininet
    from mininet.node import OVSController, OVSSwitch, RemoteController
    from mininet.link import TCLink

    if ctrl_mode == "remote":
        switch = partial(OVSSwitch, protocols="OpenFlow13")
        net = Mininet(controller=None, switch=switch, link=TCLink, autoSetMacs=True)
        net.addController("c0", controller=RemoteController, ip=ctrl_ip, port=ctrl_port)
    elif ctrl_mode == "ovs":
        net = Mininet(controller=OVSController, switch=OVSSwitch, link=TCLink, autoSetMacs=True)
    else:  # standalone: switches act as plain learning switches (safe here: the core is a chain, no loops)
        switch = partial(OVSSwitch, failMode="standalone")
        net = Mininet(controller=None, switch=switch, link=TCLink, autoSetMacs=True)

    # explicit dpids: Mininet derives them from name digits, so s1 and ap1 would collide
    for name, dpid in CORE.items():
        net.addSwitch(name, dpid=f"{dpid:016x}")
    for name, (_, dpid) in APS.items():
        net.addSwitch(name, dpid=f"{dpid:016x}")

    for a, b in CORE_LINKS:
        net.addLink(a, b)
    for name, (core, ip) in {**EDGE_SERVERS, **HONEYPOTS}.items():
        net.addHost(name, ip=f"{ip}/16")
        net.addLink(name, core)
    for name, (core, _) in APS.items():
        net.addLink(name, core)
    for i, (name, ap, _) in enumerate(IOT, 1):
        net.addHost(name, ip=f"10.0.1.{i}/16")
        net.addLink(name, ap, bw=10)

    net.addHost(ATTACKER["name"], ip=f"{ATTACKER['ip']}/16")
    net.addLink(ATTACKER["name"], ATTACKER["entry"][entry])
    return net


def draw(path, entry):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pos = {}
    for i, (n, _, _) in enumerate(IOT):
        pos[n] = (i, 0)
    for ap in APS:
        xs = [pos[n][0] for n, a, _ in IOT if a == ap]
        pos[ap] = (sum(xs) / len(xs), 1)
    for s in CORE:
        xs = [pos[a][0] for a, (c, _) in APS.items() if c == s]
        pos[s] = (sum(xs) / len(xs), 3)
    # keep servers/honeypots clear of the switch->AP lines (wider offset when only one AP hangs off the switch)
    def off(c):
        return 0.25 if sum(1 for _, (cc, _) in APS.items() if cc == c) > 1 else 0.45
    for n, (c, _) in EDGE_SERVERS.items():
        pos[n] = (pos[c][0] - off(c), 2)
    for n, (c, _) in HONEYPOTS.items():
        pos[n] = (pos[c][0] + off(c), 2)
    cx = sum(pos[s][0] for s in CORE) / len(CORE)
    pos["ctrl"] = (cx, 4.4)
    pos["def"] = (cx + 2.8, 4.4)
    pos["atk"] = (10.8, pos[ATTACKER["entry"][entry]][1])

    fig, ax = plt.subplots(figsize=(13, 6.5))

    def link(a, b, **kw):
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], zorder=1, **kw)

    for a, b in CORE_LINKS:
        link(a, b, color="#555", lw=2)
    for n, (c, _) in {**EDGE_SERVERS, **HONEYPOTS}.items():
        link(n, c, color="#555")
    for n, (c, _) in APS.items():
        link(n, c, color="#555")
    for n, a, _ in IOT:
        link(n, a, color="#999", ls=(0, (2, 2)))
    for s in CORE:
        link("ctrl", s, color="#1b7f8c", ls="--", lw=1.2)
    link("ctrl", "def", color="#1b7f8c", lw=2)
    link("atk", ATTACKER["entry"][entry], color="red", ls="--", lw=2)

    iot_names = [n for n, _, _ in IOT]
    groups = [
        (list(CORE), "#2b6cb0", "s", 300), (list(APS), "#718096", "^", 200),
        (list(EDGE_SERVERS), "#2d3748", "s", 350), (list(HONEYPOTS), "#dd6b20", "D", 250),
        (iot_names, "#a0aec0", "o", 120), (["ctrl"], "#2b6cb0", "h", 700),
        (["def"], "#38b2ac", "s", 600), (["atk"], "#e53e3e", "X", 500),
    ]
    for names, color, marker, size in groups:
        ax.scatter([pos[n][0] for n in names], [pos[n][1] for n in names],
                   c=color, marker=marker, s=size, zorder=3)

    labels = {"ctrl": "OpenFlow\nSDN controller", "def": "Defender\nRL agent (PPO)",
              "atk": "Attacker\nRL agent (PPO)", **{n: f"{n}\n{k}" for n, _, k in IOT}}
    for n, (x, y) in pos.items():
        dy = -26 if n in iot_names else (22 if n in ("ctrl", "def", "atk") else 13)
        ax.annotate(labels.get(n, n), (x, y), textcoords="offset points",
                    xytext=(0, dy), ha="center", fontsize=8)

    for y, text in [(4.4, "Control plane"), (3, "Core switches"), (2, "Edge servers\n+ honeypots"),
                    (1, "Access points"), (0, "IoT devices")]:
        ax.text(-1.7, y, text, fontsize=9, fontweight="bold", va="center", color="#444")

    ax.set_xlim(-1.9, 11.9)
    ax.set_ylim(-1.1, 5.3)
    ax.axis("off")
    ax.set_title(f"Simulated SDN / edge / IoT topology (attacker entry: {entry})")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"wrote {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entry", choices=["ap", "edge"], default="ap", help="attacker entry point")
    p.add_argument("--ctrl", choices=["remote", "ovs", "standalone"], default="remote",
                   help="remote=external controller (default), ovs=built-in test controller, "
                        "standalone=no controller")
    p.add_argument("--ctrl-ip", default="127.0.0.1")
    p.add_argument("--ctrl-port", type=int, default=6653)
    p.add_argument("--draw", metavar="PNG", help="render the topology diagram and exit (no Mininet needed)")
    p.add_argument("--no-cli", action="store_true", help="start, ping-test, and stop without the CLI")
    args = p.parse_args()

    if args.draw:
        draw(args.draw, args.entry)
        return

    from mininet.cli import CLI
    from mininet.log import setLogLevel, error

    setLogLevel("info")
    net = build_net(args.entry, args.ctrl, args.ctrl_ip, args.ctrl_port)
    net.start()
    try:
        if args.ctrl == "remote" and not net.waitConnected(timeout=15):
            error(f"*** Switches never connected to a controller at {args.ctrl_ip}:{args.ctrl_port}. "
                  "Start the controller first, or use --ctrl standalone / --ctrl ovs.\n")
            return
        net.pingAll()  # first pass may drop packets while the controller learns hosts
        net.pingAll()
        if not args.no_cli:
            CLI(net)
    finally:
        net.stop()


if __name__ == "__main__":
    main()