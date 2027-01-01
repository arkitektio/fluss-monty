"""Driving a run one result at a time, so that a run made again takes the same path.

Monty pauses a run when every branch of it waits. The driver then hands it one result, and
it runs until it waits again. Where several results are there to be handed, the first to
come is taken and the choice recorded under ``order:n``. A run made again (its agent died
and it is resumed) gets every result it had at once, but is handed them in the recorded
order, so it decides as the first run did: also where one branch fails while another still
calls, or where branches share a list.

Without a recorder the first to come is taken and nothing is kept: a run that is never made
again needs no more.
"""

import asyncio
import dataclasses
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

import pydantic_monty

from fluss_monty.keys import CallKeys

#: ``record(fn, key)``: ``await fn()`` the first time, the value recorded under ``key`` after.
#: ``Task.arecord`` is one.
Recorder = Callable[[Callable[[], Awaitable[Any]], str], Awaitable[Any]]


class LeftThePath(RuntimeError):
    """A run made again was to be handed a result it does not wait for: it is not the run it was."""


@dataclasses.dataclass
class Started:
    """A host call the sandbox made, and waits for."""

    key: str
    future: "asyncio.Future[Any]"
    finish: Callable[[Any, BaseException | None], Any]
    """Called when the sandbox is handed the outcome: what it gets, or raises what it gets."""


#: ``begin(function, args, kwargs)``: start a call of a host function the sandbox made.
Begin = Callable[[str, Sequence[Any], Mapping[str, Any]], Started]


def _slept(_value: object, error: BaseException | None) -> None:
    if error is not None:
        raise error


class Driver:
    """What one run waits for, by the sandbox's call ids.

    ``fatal`` errors of a call end the run: the sandbox never sees them, so it cannot catch
    them (a run that is not the one it was must not go on as if it were).
    """

    def __init__(
        self,
        begin: Begin,
        keys: CallKeys,
        record: Recorder | None = None,
        fatal: tuple[type[BaseException], ...] = (),
    ) -> None:
        """``keys`` counts the sleeps the sandbox takes, beside ``begin``'s calls."""
        self.begin, self.keys, self.record, self.fatal = begin, keys, record, (*fatal, LeftThePath)
        self.waiting: dict[int, Started] = {}
        self.choices = 0

    async def drive(self, paused: Any) -> Any:  # noqa: ANN401 -- Monty's snapshots
        """Answer the sandbox until it completes; its ``MontyComplete``."""
        while not isinstance(paused, pydantic_monty.MontyComplete):
            paused = await self.step(paused)
        return paused

    async def step(self, paused: Any) -> Any:  # noqa: ANN401 -- one of Monty's snapshots
        """Answer one pause of the sandbox."""
        if isinstance(paused, pydantic_monty.AsyncFutureSnapshot):
            call_id = await self._next(paused.pending_call_ids)
            return await paused.resume({call_id: await self._settle(call_id)})
        if isinstance(paused, pydantic_monty.AsyncFunctionSnapshot):
            if paused.function_name == "time.sleep":
                await asyncio.sleep(paused.args[0])
                return await paused.resume({"return_value": None})
            if paused.function_name == "asyncio.sleep":
                seconds = paused.args[0]
                self.waiting[paused.call_id] = Started(
                    self.keys.next("sleep", {"seconds": seconds}),
                    asyncio.ensure_future(asyncio.sleep(seconds)),
                    _slept,
                )
                return await paused.resume({"future": ...})
            if not paused.is_os_function:
                try:
                    self.waiting[paused.call_id] = self.begin(
                        str(paused.function_name), paused.args, paused.kwargs
                    )
                except (TypeError, LookupError) as error:
                    return await paused.resume({"exception": TypeError(str(error))})
                return await paused.resume({"future": ...})
        return await paused.resume_auto()

    async def _next(self, pending: Sequence[int]) -> int:
        """Which of the pending calls the sandbox is handed now."""
        if len(pending) == 1:
            return pending[0]

        async def first() -> str:
            futures = {self.waiting[call_id].future: call_id for call_id in pending}
            done, _ = await asyncio.wait(futures, return_when=asyncio.FIRST_COMPLETED)
            return next(
                self.waiting[call_id].key for future, call_id in futures.items() if future in done
            )

        if self.record is None:
            chosen = await first()
        else:
            self.choices += 1
            chosen = await self.record(first, f"order:{self.choices}")
        for call_id in pending:
            if self.waiting[call_id].key == chosen:
                return call_id
        raise LeftThePath(
            f"The first run was handed {chosen!r} here, which this one does not wait for"
        )

    async def _settle(self, call_id: int) -> pydantic_monty.ExternalSettledResult:
        started = self.waiting[call_id]
        await asyncio.wait([started.future])
        del self.waiting[call_id]
        if started.future.cancelled():
            raise asyncio.CancelledError
        error = started.future.exception()
        if isinstance(error, self.fatal):
            raise error
        try:
            return {
                "return_value": started.finish(None if error else started.future.result(), error)
            }
        except Exception as handed:  # noqa: BLE001 -- the sandbox's to catch
            return {"exception": handed}

    async def stop(self) -> None:
        """Cancel what the run left waiting, and wait until it ended: no call outlives its run."""
        left = [started.future for started in self.waiting.values()]
        for future in left:
            future.cancel()
        if left:
            await asyncio.shield(asyncio.gather(*left, return_exceptions=True))
