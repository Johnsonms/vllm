# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Requests added in one event loop iteration reach the engine as one message."""

import asyncio
import queue
import time
from collections import deque
from typing import Any

from vllm.pooling_params import PoolingParams
from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.core_client import AsyncMPClient, coalesce_add_requests
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

ADD = EngineCoreRequestType.ADD
ADD_BATCH = EngineCoreRequestType.ADD_BATCH
ENGINE = b"\x00\x00"


def make_request(index: int) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=f"request-{index}",
        external_req_id=f"external-{index}",
        prompt_token_ids=[1, 2, 3, index],
        mm_features=None,
        sampling_params=None,
        pooling_params=PoolingParams(),
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


class RecordingSocket:
    def __init__(self) -> None:
        self.messages: list[tuple[Any, ...]] = []

    def send_multipart(self, message, copy: bool = True) -> asyncio.Future[None]:
        self.messages.append(tuple(message))
        future = asyncio.get_running_loop().create_future()
        future.set_result(None)
        return future


def make_client() -> tuple[AsyncMPClient, RecordingSocket]:
    """An AsyncMPClient with just the state used to send requests."""
    client = object.__new__(AsyncMPClient)
    socket = RecordingSocket()
    client.client_index = 0
    client.core_engine = ENGINE
    client.encoder = MsgpackEncoder()
    client.input_socket = socket  # type: ignore[assignment]
    client._pending_adds = None
    client.ensure_alive = lambda: None  # type: ignore[method-assign]
    client._ensure_output_queue_task = lambda: None  # type: ignore[method-assign]
    return client, socket


def message_types(socket: RecordingSocket) -> list[EngineCoreRequestType]:
    return [EngineCoreRequestType(bytes(message[1])) for message in socket.messages]


def test_adds_of_one_loop_iteration_are_sent_as_one_message():
    client, socket = make_client()
    requests = [make_request(i) for i in range(4)]

    async def add_all() -> None:
        with coalesce_add_requests():
            await asyncio.gather(
                *(client.add_request_async(request) for request in requests)
            )

    asyncio.run(add_all())

    assert message_types(socket) == [ADD_BATCH]
    engine, _, *frames = socket.messages[0]
    assert engine == ENGINE
    decoded = MsgpackDecoder(list[EngineCoreRequest]).decode(frames)
    assert [request.request_id for request in decoded] == [
        request.request_id for request in requests
    ]
    assert [list(request.prompt_token_ids) for request in decoded] == [
        request.prompt_token_ids for request in requests
    ]


def test_one_add_and_adds_outside_the_scope_are_sent_one_by_one():
    client, socket = make_client()

    async def add() -> None:
        with coalesce_add_requests():
            await client.add_request_async(make_request(0))
        await asyncio.gather(
            client.add_request_async(make_request(1)),
            client.add_request_async(make_request(2)),
        )

    asyncio.run(add())

    assert message_types(socket) == [ADD, ADD, ADD]


def test_send_failure_reaches_every_caller():
    client, _ = make_client()

    def fail() -> None:
        raise RuntimeError("engine is dead")

    client.ensure_alive = fail  # type: ignore[method-assign]

    async def add_all() -> list[Any]:
        with coalesce_add_requests():
            return await asyncio.gather(
                *(client.add_request_async(make_request(i)) for i in range(3)),
                return_exceptions=True,
            )

    results = asyncio.run(add_all())

    assert [str(result) for result in results] == ["engine is dead"] * 3
    assert client._pending_adds is None


def make_engine() -> tuple[EngineCoreProc, list[Any]]:
    """An EngineCoreProc with just the state used by input handling."""
    engine = object.__new__(EngineCoreProc)
    engine.input_queue = queue.Queue()
    engine._deferred_inputs = deque()
    engine._reject_add_in_shutdown = lambda request: False  # type: ignore[method-assign]
    engine._reject_add_while_paused = lambda request: request == "paused"  # type: ignore[method-assign]
    added: list[Any] = []

    def add_request(request: Any, request_wave: int = 0) -> None:
        added.append((request, request_wave))

    engine.add_request = add_request  # type: ignore[method-assign]
    return engine, added


def test_engine_admits_every_request_of_a_batch():
    engine, added = make_engine()

    engine._handle_client_request(ADD_BATCH, [("a", 0), ("paused", 0), ("b", 1)])

    assert added == [("a", 0), ("b", 1)]
