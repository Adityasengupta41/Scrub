import pytest

from ytrag.client_ip import visitor_address

VISITOR = "203.0.113.7"
CLOUDFLARE = "104.23.160.10"
RENDER = "10.16.5.2"


@pytest.mark.parametrize(
    ("forwarded", "expected"),
    [
        # What Render sent on 2026-12-23, with a made-up visitor.
        (f"{VISITOR}, {CLOUDFLARE}, {RENDER}", VISITOR),
        (f"198.51.100.1, {VISITOR}, {CLOUDFLARE}, {RENDER}", VISITOR),
        (f"made-up, {VISITOR}, {CLOUDFLARE}, {RENDER}", VISITOR),
        (VISITOR, VISITOR),
        (f"2001:db8::7, {CLOUDFLARE}, {RENDER}", "2001:db8::7"),
        ("198.51.100.1, 2001:DB8:0::7, 2606:4700::1, fd12::5", "2001:db8::7"),
        (f"{CLOUDFLARE}, {RENDER}", None),
        ("made-up", None),
        ("", None),
    ],
)
def test_the_visitor_is_the_last_address_that_is_no_proxy(
    forwarded: str, expected: str | None
) -> None:
    assert visitor_address(forwarded) == expected


@pytest.mark.parametrize(
    "proxy",
    [
        "10.255.255.255",
        "172.16.0.1",
        "172.31.255.255",
        "192.168.1.1",
        "127.0.0.1",
        "169.254.1.1",
        "100.64.0.1",
        "::1",
        "fdff::1",
        "fe80::1",
        "104.16.0.1",
        "104.27.255.255",
        "172.71.255.255",
        "2a06:98c7::1",
    ],
)
def test_internal_and_cloudflare_addresses_are_skipped(proxy: str) -> None:
    assert visitor_address(f"{VISITOR}, {proxy}") == VISITOR


@pytest.mark.parametrize(
    "outside", ["11.0.0.1", "172.32.0.1", "192.169.0.1", "104.28.0.1", "172.72.0.1", "2a06:98c8::1"]
)
def test_an_address_just_outside_those_ranges_is_a_visitor(outside: str) -> None:
    assert visitor_address(f"{VISITOR}, {outside}") == outside
