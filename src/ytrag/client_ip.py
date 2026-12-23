"""Find the visitor's address behind the proxies in front of the live site."""

import ipaddress

INTERNAL = (
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "127.0.0.0/8",
    "169.254.0.0/16",
    "100.64.0.0/10",
    "::1/128",
    "fc00::/7",
    "fe80::/10",
)
# From https://www.cloudflare.com/ips-v4 and /ips-v6 on 2026-12-23. If Cloudflare adds a range
# that is missing here, everyone who comes through it shares one limit.
CLOUDFLARE = (
    "173.245.48.0/20",
    "103.21.244.0/22",
    "103.22.200.0/22",
    "103.31.4.0/22",
    "141.101.64.0/18",
    "108.162.192.0/18",
    "190.93.240.0/20",
    "188.114.96.0/20",
    "197.234.240.0/22",
    "198.41.128.0/17",
    "162.158.0.0/15",
    "104.16.0.0/13",
    "104.24.0.0/14",
    "172.64.0.0/13",
    "131.0.72.0/22",
    "2400:cb00::/32",
    "2606:4700::/32",
    "2803:f800::/32",
    "2405:b500::/32",
    "2405:8100::/32",
    "2a06:98c0::/29",
    "2c0f:f248::/32",
)
PROXIES = tuple(ipaddress.ip_network(network) for network in (*INTERNAL, *CLOUDFLARE))


def visitor_address(forwarded: str) -> str | None:
    """The visitor in an X-Forwarded-For value, or None if it names only proxies.

    Each proxy adds the address it was called from at the end, so the search starts there. What a
    visitor sends themselves stays at the front, and is not reached.
    """
    for part in reversed(forwarded.split(",")):
        try:
            address = ipaddress.ip_address(part.strip())
        except ValueError:
            continue
        if not any(address in network for network in PROXIES):
            return str(address)
    return None
