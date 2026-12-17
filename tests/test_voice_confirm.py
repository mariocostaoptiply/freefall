"""Answering the confirmation pill by voice: push to talk while it is up."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from freefall.audio.utterance import is_yes
from freefall.config import Config
from freefall.server.session import Session


@pytest.mark.parametrize(
    "text",
    ["sim", "Sim.", "yes", "Yes, send it.", "envia", "ok envia", "sim sim", "pode enviar", "Okay.", "ja", "freefall yes"],
)
def test_a_plain_yes_approves(text):
    assert is_yes(text)


@pytest.mark.parametrize(
    "text",
    ["não", "no", "cancel", "", "yes but change the text first", "send it to the other agent", "stop", "sim não"],
)
def test_anything_else_is_not_a_yes(text):
    assert not is_yes(text)


def answer(transcript, pending=True):
    async def go():
        s = Session(Config())
        s.emit = AsyncMock()
        s.start = AsyncMock()
        s.stop = AsyncMock()
        future = asyncio.get_running_loop().create_future()
        if pending:
            s.pending["c1"] = future
            s.confirm_key = "c1"
        await s.listen(b"", transcript=transcript)
        result = future.result() if future.done() else None
        s.stops_before_close = s.stop.await_count
        await s.close()
        return s, result

    return asyncio.run(go())


def closed(s):
    return [c.kwargs for c in s.emit.await_args_list if c.args and c.args[0] == "confirm.closed"]


def test_a_spoken_yes_answers_the_pill_and_starts_nothing():
    s, result = answer("Sim.")
    assert result is True
    assert closed(s) == [{"confirm_id": "c1", "approved": True}]
    s.start.assert_not_awaited()


def test_a_spoken_no_or_anything_else_declines():
    for text in ("não", "change the message first"):
        s, result = answer(text)
        assert result is False
        assert closed(s) == [{"confirm_id": "c1", "approved": False}]
        s.start.assert_not_awaited()


def test_stop_declines_and_stops():
    s, result = answer("stop")
    assert result is False
    assert s.stops_before_close == 1


def test_without_a_pill_speech_is_a_task_as_before():
    s, _ = answer("sim", pending=False)
    assert closed(s) == []
    s.start.assert_awaited_once()
