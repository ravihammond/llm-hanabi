# Keeping qBittorrent bound to Proton VPN on macOS

Research date: 2026-08-13

## Recommendation

For the native macOS apps, the simplest durable configuration is:

- qBittorrent **Network interface**: `Any interface`
- qBittorrent **Optional IP address to bind to**: `10.2.0.2`

This avoids the changing `utunN` identifier. Proton hardcodes `10.2.0.2/32`
as its WireGuard client address, while qBittorrent can bind its listen and
outgoing sockets to a specific local IP address. When Proton disconnects and
the address disappears, qBittorrent retains the unavailable literal address
instead of falling back to all interfaces, so new BitTorrent traffic fails
closed.

This is supported by the implementations, but Proton's published torrent guide
documents interface-name binding, not this IP-binding configuration. Treat it
as a technical workaround and verify it locally by disconnecting Proton while
a legal test torrent is active. Transfers must stop; after reconnecting several
times, they should resume without changing the qBittorrent setting.

The Mac inspected during this research was running qBittorrent 5.0.3 and
Proton VPN 6.5.1, with Proton on `utun7` at `10.2.0.2` and Tailscale on
`utun0` at `100.98.118.77`. The current official qBittorrent release is 5.2.3,
but the source links below use the installed 5.0.3 where behavior is
version-sensitive. [qBittorrent 5.2.3 release](https://github.com/qbittorrent/qBittorrent/releases/tag/release-5.2.3)

## Why an exact `utunN` cannot remain stable

Darwin's `utun` driver does not support arbitrary friendly interface names.
Proton's WireGuard implementation says a caller must request a free explicit
`utunN` or let the kernel select the number. Consequently, qBittorrent cannot
bind to a stable macOS name such as `ProtonVPN`.
[Proton wireguard-go macOS notes](https://github.com/ProtonVPN/wireguard-go#macos)

Proton's official instructions therefore tell macOS users to compare
`ifconfig` before and after connecting and select the newly appearing
interface; they also warn that changing VPN protocols requires updating the
setting. Proton gives `utun5` only as an example, not a universal value.
[Proton's qBittorrent binding instructions](https://protonvpn.com/support/bittorrent-vpn#macos)

qBittorrent does not provide a wildcard or provider-aware selector. Version
5.0.3 compares the configured value to `QNetworkInterface::name()` using exact
equality, then performs an exact `QNetworkInterface::interfaceFromName()`
lookup. Therefore `utun*`, `utun`, a regular expression, or `ProtonVPN` will
not follow a renumbered interface.
[Web API exact matching](https://github.com/qbittorrent/qBittorrent/blob/release-5.0.3/src/webui/api/appcontroller.cpp#L945-L959)
[Runtime exact lookup](https://github.com/qbittorrent/qBittorrent/blob/release-5.0.3/src/base/bittorrent/sessionimpl.cpp#L3320-L3327)

## Why the stable-IP configuration works

Proton's current macOS source hardcodes the WireGuard client address as
`10.2.0.2/32` and the allowed range as `0.0.0.0/0`.
[Proton WireGuard configuration](https://github.com/ProtonVPN/ios-mac-app/blob/6973fc1f7703314d80cada3eba377766c55710e5/libraries/Foundations/Domain/Sources/Domain/Client%20Config/WireguardConfig.swift#L34-L40)
The new Proton Protocols tunnel implementation likewise assigns `10.2.0.2`
with a `/32` mask and installs the default IPv4 route.
[ProTUN network settings](https://github.com/ProtonVPN/ios-mac-app/blob/6973fc1f7703314d80cada3eba377766c55710e5/libraries/Core/NEProviders/Sources/ProTUNExtension/Settings.swift#L31-L49)
Proton also publicly explains that every WireGuard connection begins with the
same internal address, `10.2.0.2`.
[Proton's WireGuard privacy explanation](https://protonvpn.com/support/wireguard-privacy)

In qBittorrent 5.0.3:

- selecting `Any interface` permits choosing any current local address in the
  optional-address control;
  [address dropdown implementation](https://github.com/qbittorrent/qBittorrent/blob/release-5.0.3/src/gui/advancedsettings.cpp#L415-L450)
- the chosen IP is supplied to both libtorrent's listening endpoints and
  `outgoing_interfaces`;
  [libtorrent settings construction](https://github.com/qbittorrent/qBittorrent/blob/release-5.0.3/src/base/bittorrent/sessionimpl.cpp#L2073-L2139)
- if that configured address is absent, qBittorrent still passes the literal
  address to libtorrent rather than substituting `0.0.0.0`, `::`, or another
  interface.
  [missing-address behavior](https://github.com/qbittorrent/qBittorrent/blob/release-5.0.3/src/base/bittorrent/sessionimpl.cpp#L3260-L3317)

Libtorrent documents that `listen_interfaces` accepts an IP or device name and
that `outgoing_interfaces` binds outgoing peer connections to the configured
IP/device. It also documents that a nonexistent configured device produces no
listen socket rather than selecting another one.
[libtorrent settings reference](https://www.libtorrent.org/reference-Settings.html#listen_interfaces)

### Protocol scope

The `10.2.0.2` evidence directly covers Proton's WireGuard configuration and
the current ProTUN implementation. Proton's protocol model groups UDP, TCP,
and TLS as WireGuard transports, and Proton describes Stealth as WireGuard
tunneled over TLS. Thus it covers WireGuard UDP, WireGuard TCP, Stealth, and
Smart Protocol when Smart selects one of those transports.
[Proton protocol model](https://github.com/ProtonVPN/ios-mac-app/blob/6973fc1f7703314d80cada3eba377766c55710e5/libraries/Foundations/Domain/Sources/Domain/Features/VpnProtocol.swift#L21-L44)
[Proton's Stealth description](https://protonvpn.com/blog/stealth-vpn-protocol)

It is not established for legacy IKEv2 or a separately configured OpenVPN
client. Proton announced in March 2026 that it was removing IKEv2 from the
macOS app; until it is absent from the particular installed app/profile, set
the protocol explicitly to WireGuard rather than relying on this address with
IKEv2. [Proton's IKEv2 retirement notice](https://protonvpn.com/blog/ikev2-ending)

### Reconnection and caveats

The binding remains fail-closed while `10.2.0.2` is absent. Automatic recovery
after an interface disappears and reappears has had at least one open
qBittorrent report on a different platform/version, so reconnect behavior
should be tested rather than assumed. If it remains stalled after Proton
reconnects, restarting qBittorrent or reapplying the same address should reopen
the sockets; it does not require discovering a new `utunN`.
[qBittorrent reconnect issue #21288](https://github.com/qbittorrent/qBittorrent/issues/21288)

Other limitations are:

- Proton could change the hardcoded address in a future app release.
- Another active tunnel could theoretically own `10.2.0.2`; it did not on the
  inspected Mac.
- An IP bind associates sockets with the address. Its safety here also relies
  on that address being unique to Proton and Proton installing the route
  through its tunnel.
- Keep Proton's macOS kill switch enabled as a second layer, but not as a
  replacement for binding. Proton documents a brief exposure window while
  switching servers on macOS, and its torrent guide says selecting the wrong
  qBittorrent connection can expose the real IP even with kill switch enabled.
  [Proton kill-switch behavior](https://protonvpn.com/support/what-is-kill-switch)

## Automation if IP binding is unsuitable

qBittorrent's Web API supports reading `current_network_interface` and
`current_interface_address`, and `app/setPreferences` accepts a partial update.
The setters trigger a live libtorrent reconfiguration, so an automation does
not need to edit `qBittorrent.ini` or restart the application.
[qBittorrent Web API preferences](https://github.com/qbittorrent/qBittorrent/wiki/WebUI-API-%28qBittorrent-5.0%29#get-application-preferences)
[qBittorrent Web API updates](https://github.com/qbittorrent/qBittorrent/wiki/WebUI-API-%28qBittorrent-5.0%29#set-application-preferences)
[live interface/address setters](https://github.com/qbittorrent/qBittorrent/blob/release-5.0.3/src/base/bittorrent/sessionimpl.cpp#L3623-L3658)

A safe local `launchd` watcher would:

1. detect the unique `utunN` that currently owns `10.2.0.2`;
2. verify the current Internet route uses the same interface;
3. POST `{"current_network_interface":"utunN","current_interface_address":""}`
   to the loopback-only qBittorrent Web API; and
4. if detection is absent or ambiguous, leave qBittorrent bound to its old,
   now-invalid interface.

The failure path must never send an empty `current_network_interface`, because
empty means **Any interface** and would fail open. On qBittorrent 5.0.3 the
watcher should use normal local WebUI cookie authentication; API-key support
arrived later.

## Existing projects

No maintained, Proton-specific native-macOS tool for this exact interface
rebinding problem was found.

- [`vpn-rebind-qbitorrent`](https://github.com/nctrnlgz/vpn-rebind-qbitorrent)
  is a small macOS shell script that looks for any `utun` with a `10.*`
  address, edits the qBittorrent file, prompts interactively, and restarts the
  app. It is not Proton-specific or continuously automatic, and its broad
  detection is unsafe when multiple VPNs are present.
- [`mullvad_autobind`](https://github.com/weirdindiankid/mullvad_autobind)
  demonstrates a `launchd` network watcher, but is Mullvad-specific. Its
  fallback accepts an unverified tunnel and it force-kills qBittorrent before
  editing configuration, so it should not be installed unmodified for Proton.
- Proton port-sync tools solve Proton's changing forwarded **port**, not the
  changing macOS interface, so they do not solve this problem.
- Docker qBittorrent behind Gluetun is the established stronger alternative.
  qBittorrent shares Gluetun's network namespace and Gluetun's firewall acts as
  a kill switch, eliminating host `utunN` selection. It replaces the native Mac
  GUI workflow and is excessive if the stable-IP configuration passes the
  disconnect/reconnect test.
  [Gluetun Proton setup](https://github.com/qdm12/gluetun-wiki/blob/main/setup/providers/protonvpn.md)
  [sharing Gluetun's network stack](https://github.com/qdm12/gluetun-wiki/blob/main/setup/connect-a-container-to-gluetun.md)
  [Gluetun firewall behavior](https://github.com/qdm12/gluetun-wiki/blob/main/faq/firewall.md)

