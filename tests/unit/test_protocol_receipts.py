from __future__ import annotations

import pytest

from aiowapy.creds import generate_credentials
from aiowapy.protocol.receipts import (
    MAX_RETRY_COUNT,
    RECEIPT_DELIVERY,
    RECEIPT_READ,
    RECEIPT_RETRY,
    IncomingReceipt,
    ReceiptError,
    base_receipt_attrs,
    build_receipt,
    build_retry_receipt,
    parse_receipt,
)
from aiowapy.protocol.stream import child
from aiowapy.protocol.wabinary import Node, decode_node, encode_node

INCOMING = Node(
    tag="message",
    attrs={"id": "ABC", "from": "491234567890@s.whatsapp.net", "t": "1793474837"},
)


def test_base_attrs_copy_id_and_sender() -> None:
    assert base_receipt_attrs(INCOMING) == {"id": "ABC", "to": "491234567890@s.whatsapp.net"}


def test_base_attrs_carry_group_routing() -> None:
    node = Node(
        tag="message",
        attrs={"id": "1", "from": "group@g.us", "participant": "member@s.whatsapp.net"},
    )
    attrs = base_receipt_attrs(node)
    assert attrs["participant"] == "member@s.whatsapp.net"


def test_base_attrs_require_id_and_sender() -> None:
    with pytest.raises(ReceiptError):
        base_receipt_attrs(Node(tag="message", attrs={"id": "1"}))


def test_delivery_and_read_receipts() -> None:
    delivery = build_receipt(INCOMING, receipt_type=RECEIPT_DELIVERY)
    read = build_receipt(INCOMING, receipt_type=RECEIPT_READ)
    assert delivery.tag == "receipt"
    assert delivery.attrs["type"] == "delivery"
    assert read.attrs["type"] == "read"
    assert delivery.content is None


def test_unsupported_receipt_type() -> None:
    with pytest.raises(ReceiptError):
        build_receipt(INCOMING, receipt_type="retry")


def test_first_retry_receipt_carries_no_keys() -> None:
    credentials = generate_credentials()
    receipt = build_retry_receipt(INCOMING, credentials)
    assert receipt.attrs["type"] == RECEIPT_RETRY
    retry = child(receipt, "retry")
    assert retry is not None
    assert retry.attrs == {"count": "1", "id": "ABC", "t": "1793474837", "v": "1"}
    registration = child(receipt, "registration")
    assert registration is not None
    assert int.from_bytes(registration.content, "big") == credentials.registration_id  # type: ignore[arg-type]
    assert child(receipt, "keys") is None


def test_second_retry_receipt_carries_keys() -> None:
    credentials = generate_credentials()
    receipt = build_retry_receipt(INCOMING, credentials, count=2, one_time_prekey=(3, b"\x01" * 32))
    keys = child(receipt, "keys")
    assert keys is not None and isinstance(keys.content, list)
    assert [item.tag for item in keys.content] == ["type", "identity", "key", "skey"]


def test_retry_limit_is_enforced() -> None:
    credentials = generate_credentials()
    with pytest.raises(ReceiptError):
        build_retry_receipt(INCOMING, credentials, count=MAX_RETRY_COUNT + 1)
    with pytest.raises(ReceiptError):
        build_retry_receipt(INCOMING, credentials, count=0)


def test_second_retry_requires_a_prekey() -> None:
    credentials = generate_credentials()
    with pytest.raises(ReceiptError):
        build_retry_receipt(INCOMING, credentials, count=2)


def test_receipt_roundtrips() -> None:
    credentials = generate_credentials()
    receipt = build_retry_receipt(INCOMING, credentials, count=2, one_time_prekey=(3, b"\x02" * 32))
    assert decode_node(encode_node(receipt)) == receipt


def test_parse_receipt_returns_none_for_non_receipt_node() -> None:
    assert (
        parse_receipt(Node(tag="message", attrs={"id": "1", "from": "user@s.whatsapp.net"})) is None
    )
    assert parse_receipt(Node(tag="iq", attrs={"type": "result"})) is None


def test_parse_receipt_returns_none_when_missing_from_or_id() -> None:
    assert parse_receipt(Node(tag="receipt", attrs={"id": "1"})) is None
    assert parse_receipt(Node(tag="receipt", attrs={"from": "user@s.whatsapp.net"})) is None
    assert parse_receipt(Node(tag="receipt", attrs={})) is None


def test_parse_receipt_single_message_id() -> None:
    node = Node(
        tag="receipt",
        attrs={
            "id": "ABC",
            "from": "491234567890@s.whatsapp.net",
            "type": "delivery",
            "t": "1793474837",
        },
    )
    result = parse_receipt(node)
    assert isinstance(result, IncomingReceipt)
    assert result.chat_jid == "491234567890@s.whatsapp.net"
    assert result.sender_jid == "491234567890@s.whatsapp.net"
    assert result.message_ids == ("ABC",)
    assert result.receipt_type == "delivery"
    assert result.timestamp == 1793474837
    assert result.is_group is False


def test_parse_receipt_group_with_participant() -> None:
    node = Node(
        tag="receipt",
        attrs={
            "id": "XYZ",
            "from": "group@g.us",
            "participant": "member@s.whatsapp.net",
            "type": "read",
            "t": "1793474900",
        },
    )
    result = parse_receipt(node)
    assert isinstance(result, IncomingReceipt)
    assert result.chat_jid == "group@g.us"
    assert result.sender_jid == "member@s.whatsapp.net"
    assert result.message_ids == ("XYZ",)
    assert result.receipt_type == "read"
    assert result.timestamp == 1793474900
    assert result.is_group is True


def test_parse_receipt_group_with_list_of_ids() -> None:
    listing = Node(
        tag="list",
        attrs={},
        content=[
            Node(tag="item", attrs={"id": "msg1"}),
            Node(tag="item", attrs={"id": "msg2"}),
            Node(tag="item", attrs={"id": "msg3"}),
        ],
    )
    node = Node(
        tag="receipt",
        attrs={"id": "fallback", "from": "group@g.us", "type": "delivery", "t": "1793475000"},
        content=[listing],
    )
    result = parse_receipt(node)
    assert isinstance(result, IncomingReceipt)
    assert result.message_ids == ("msg1", "msg2", "msg3")
    assert result.chat_jid == "group@g.us"
    assert result.sender_jid == "group@g.us"
    assert result.receipt_type == "delivery"
    assert result.timestamp == 1793475000
    assert result.is_group is True


def test_parse_receipt_group_list_with_missing_item_id_fallbacks_to_main() -> None:
    listing = Node(
        tag="list",
        attrs={},
        content=[
            Node(tag="item", attrs={"id": "msg1"}),
            Node(tag="item", attrs={}),  # missing id
            Node(tag="item", attrs={"id": "msg3"}),
        ],
    )
    node = Node(
        tag="receipt",
        attrs={"id": "fallback-main", "from": "group@g.us", "type": "delivery"},
        content=[listing],
    )
    result = parse_receipt(node)
    assert isinstance(result, IncomingReceipt)
    # Items with missing id are filtered out; main id not used as fallback
    # when there are valid items
    assert result.message_ids == ("msg1", "msg3")


def test_parse_receipt_group_list_with_no_usable_items_fallbacks_to_main_id() -> None:
    listing = Node(
        tag="list",
        attrs={},
        content=[
            Node(tag="item", attrs={}),  # no id
            Node(tag="item", attrs={}),  # no id
        ],
    )
    node = Node(
        tag="receipt",
        attrs={"id": "main-fallback", "from": "group@g.us", "type": "read"},
        content=[listing],
    )
    result = parse_receipt(node)
    assert isinstance(result, IncomingReceipt)
    assert result.message_ids == ("main-fallback",)


def test_parse_receipt_with_retry_info() -> None:
    retry_node = Node(
        tag="retry",
        attrs={"count": "2", "id": "RETRY-ID"},
    )
    node = Node(
        tag="receipt",
        attrs={"id": "ABC", "from": "user@s.whatsapp.net", "type": "retry"},
        content=[retry_node],
    )
    result = parse_receipt(node)
    assert isinstance(result, IncomingReceipt)
    assert result.receipt_type == "retry"
    assert result.retry_count == 2
    assert result.retry_id == "RETRY-ID"


def test_parse_receipt_invalid_timestamp_defaults_to_none() -> None:
    node = Node(
        tag="receipt",
        attrs={"id": "ABC", "from": "user@s.whatsapp.net", "type": "delivery", "t": "not-a-number"},
    )
    result = parse_receipt(node)
    assert isinstance(result, IncomingReceipt)
    assert result.timestamp is None


def test_parse_receipt_unrelated_node_returns_none() -> None:
    # Node with receipt tag but missing required attributes
    assert parse_receipt(Node(tag="receipt", attrs={"type": "delivery"})) is None
    # Node with different tag
    assert parse_receipt(Node(tag="ack", attrs={"id": "1", "from": "user@s.whatsapp.net"})) is None
