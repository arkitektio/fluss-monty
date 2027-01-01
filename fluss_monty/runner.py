"""Run a Python flow in Monty.

Every run type-checks the source again against the stubs of its manifest before calling the
entrypoint, in the same session: what a run may call is decided by the manifest it is given
now, not by what a validation once reported. Only the manifest's actions are bound, as
``async`` host functions that go out through ``call`` -- in a rekuest task, each one is a
child task of the run.

A run is a workflow: when its agent dies it is run again from the start, and each call it
already made is found again by its call key. Gathered calls reach the host in whatever order
their siblings' results allow, so a key cannot count calls in arrival order -- two calls of
one action could trade keys, and each would be answered with the other's result. A key is
the action, its arguments, and how often that exact call was made before: interleaving can
only swap identical calls, and a call whose arguments changed is a new one.

A run made again gets its results at once, where the first run got them one by one. It
takes the same path only if it is handed them in the same order: given a ``record``, the
:class:`~fluss_monty.driver.Driver` keeps that order.
"""

import asyncio
import dataclasses
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

import pydantic_monty

from fluss_monty.driver import Driver, Recorder, Started
from fluss_monty.keys import CallKeys
from fluss_monty.manifest import (
    ManifestAction,
    bind_arguments,
    build_stubs,
    check_manifest,
    unwrap_returns,
)
from fluss_monty.models import PortLike, kind_of
from fluss_monty.ports import port_identifiers
from fluss_monty.validate import SCRIPT_NAME, SourceError, analyse

logger = logging.getLogger(__name__)

#: ``call(action, kwargs, call_key)`` -> the action's returns dict.
Caller = Callable[[ManifestAction, dict[str, Any], str], Awaitable[Mapping[str, Any] | None]]
PrintCallback = Callable[[str, str], None]

_KWARGS = "__flow_kwargs__"


@dataclasses.dataclass(frozen=True)
class PythonFlowLimits:
    """What one run may use. The durations count sandbox time only, never time spent in actions."""

    max_suspensions: int = 10_000
    """Action calls (and other host round trips) per run."""
    max_memory: int | None = 512 * 1024 * 1024
    max_feed_duration_secs: float | None = 600.0
    max_turn_duration_secs: float | None = 60.0
    max_recursion_depth: int | None = None

    def resource_limits(self) -> pydantic_monty.ResourceLimits:
        """These limits as Monty takes them."""
        limits: pydantic_monty.ResourceLimits = {"max_suspensions": self.max_suspensions}
        for field in (
            "max_memory",
            "max_feed_duration_secs",
            "max_turn_duration_secs",
            "max_recursion_depth",
        ):
            value = getattr(self, field)
            if value is not None:
                limits[field] = value  # type: ignore[literal-required]
        return limits


class PythonFlowError(Exception):
    """The flow did not produce its returns: it failed its checks, raised, or returned the wrong shape."""

    def __init__(self, message: str, *, traceback: str | None = None) -> None:
        """``traceback`` is the sandbox's, when the flow raised."""
        super().__init__(message)
        self.traceback = traceback


class ActionCallError(RuntimeError):
    """An action the flow called failed; raised inside the sandbox, where the flow may catch it."""


async def _answered_by_the_driver(*_args: Any, **_kwargs: Any) -> None:  # noqa: ANN401
    """Names a host function in the sandbox; the driver answers its calls itself."""


def _signature(ports: Sequence[PortLike]) -> list[tuple[str, str, str | None, bool]]:
    """What must agree between a stored and a derived port list (top level)."""
    return [
        (
            port.key,
            kind_of(port),
            getattr(port, "identifier", None),
            bool(getattr(port, "nullable", False)),
        )
        for port in ports
    ]


def pack_returns(value: Any, ports: Sequence[PortLike]) -> dict[str, Any]:  # noqa: ANN401 -- what the entrypoint returned
    """The entrypoint's return value as the returns dict (the inverse of the stub convention)."""
    if not ports:
        return {}
    if isinstance(value, pydantic_monty.MontyClassProxy):
        return {port.key: value.attributes[port.key] for port in ports}
    if len(ports) == 1:
        return {ports[0].key: value}
    if not isinstance(value, (tuple, list)) or len(value) != len(ports):
        raise PythonFlowError(f"The entrypoint must return {len(ports)} values, got {value!r}")
    return {port.key: item for port, item in zip(ports, value)}


async def arun_python_flow(
    source: str,
    kwargs: Mapping[str, Any],
    actions: Sequence[ManifestAction],
    call: Caller,
    *,
    entrypoint: str = "main",
    args: Sequence[PortLike] = (),
    returns: Sequence[PortLike] = (),
    pool: pydantic_monty.AsyncMonty | None = None,
    limits: PythonFlowLimits | None = None,
    print_callback: PrintCallback | None = None,
    os_policy: pydantic_monty.OSPolicy | None = None,
    record: Recorder | None = None,
    fatal: tuple[type[BaseException], ...] = (),
) -> dict[str, Any]:
    """Run ``entrypoint(**kwargs)`` of ``source`` with ``actions`` bound; its returns by port key.

    ``args``/``returns`` are the flow's stored ports: the structures they name are typed in the
    stubs, and ``returns`` names the keys of the result. ``os_policy`` is the sandbox's clock and
    ``random`` policy: a fixed seed makes a run made again make the same calls (and find them).
    ``record`` keeps the order the run is handed its results in (``task.arecord``), and a call
    failing with a ``fatal`` error ends the run where the flow cannot catch it.
    """
    if pool is None:
        async with pydantic_monty.AsyncMonty(min_processes=1, max_processes=1) as own_pool:
            return await arun_python_flow(
                source,
                kwargs,
                actions,
                call,
                entrypoint=entrypoint,
                args=args,
                returns=returns,
                pool=own_pool,
                limits=limits,
                print_callback=print_callback,
                os_policy=os_policy,
                record=record,
                fatal=fatal,
            )

    check_manifest(actions, reserved=[entrypoint])
    stubs, classes = build_stubs(actions, port_identifiers(args) | port_identifiers(returns))
    # The run's ports are the source's, derived again: stored ones only have to agree with them.
    try:
        derived_args, derived_returns = analyse(source, entrypoint, classes)
    except SourceError as error:
        raise PythonFlowError(f"The flow's source does not validate: {error}") from error
    for stored, derived, side in (
        (args, derived_args, "arguments"),
        (returns, derived_returns, "returns"),
    ):
        if stored and _signature(stored) != _signature(derived):
            raise PythonFlowError(
                f"The flow's stored {side} {_signature(stored)} do not match its source's {_signature(derived)}"
            )
    keys = CallKeys()
    by_alias = {entry.alias: entry for entry in actions}

    def begin(function: str, given: Sequence[Any], named: Mapping[str, Any]) -> Started:
        entry = by_alias[function]
        bound = bind_arguments(entry, tuple(given), dict(named))
        call_key = keys.next(entry.alias, bound)

        def finish(returns: Mapping[str, Any] | None, error: BaseException | None) -> Any:  # noqa: ANN401 -- the stub types it
            if error is not None:
                raise ActionCallError(f"{entry.alias} failed: {error}") from error
            return unwrap_returns(entry, dict(returns) if returns is not None else None)

        return Started(call_key, asyncio.ensure_future(call(entry, bound, call_key)), finish)

    driver = Driver(begin, keys, record, fatal)
    printer = print_callback or (
        lambda stream, text: logger.info("[%s] %s", stream, text.rstrip("\n"))
    )

    async with pool.checkout(
        script_name=SCRIPT_NAME,
        limits=(limits or PythonFlowLimits()).resource_limits(),
        type_check=True,
        type_check_stubs=stubs,
        type_check_format="concise",
        # A sleep is a pause the run is handed back in order, like a call.
        os_policy={**(os_policy or {}), "sleep": "call_host"},
    ) as session:
        try:
            await session.feed_run(source, print_callback=printer)
        except (pydantic_monty.MontyTypingError, pydantic_monty.MontySyntaxError) as error:
            raise PythonFlowError(
                f"The flow does not check against its manifest:\n{error.display()}"
            ) from error
        except pydantic_monty.MontyRuntimeError as error:
            raise PythonFlowError(str(error), traceback=error.display()) from error

        try:
            paused = await session.feed_start(
                f"await {entrypoint}(**{_KWARGS})",
                inputs={_KWARGS: dict(kwargs)},
                external_lookup=dict.fromkeys(by_alias, _answered_by_the_driver),
                print_callback=printer,
                skip_type_check=True,
            )
            value = (await driver.drive(paused)).output
        except pydantic_monty.MontyRuntimeError as error:
            raise PythonFlowError(str(error), traceback=error.display()) from error
        finally:
            await driver.stop()

    return pack_returns(value, derived_returns)
