"""Flows written like a small ``@app.workflow``: agents and the task are parameters of ``main``.

    async def main(scope: Openuc, positions: list[float], task: Task) -> list[MikroImage]:
        images = []
        for x in positions:
            await scope.move(x)
            images.append(await scope.snap())
        return images

:func:`~fluss_monty.runner.arun_python_flow` knows stateless actions as functions; this adds:

- an **agent** parameter (``scope: Openuc``) is an object with one method per action of that app,
  bound to one agent for the whole run, as a parameter annotated with an ``@app.declare`` class is;
- **``Task``** is a small part of arkitekt's ``Task``: ``progress``, ``log``, ``now``, ``hold``.

The sandbox takes no host objects, so each is a class defined in the sandbox whose methods
forward to one host function. That function checks the name it is given against the binding.
"""

import ast
import asyncio
import copy
import dataclasses
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Protocol

import pydantic_monty

from fluss_monty.driver import Driver, Started
from fluss_monty.keys import CallKeys
from fluss_monty.manifest import (
    ManifestAction,
    ManifestError,
    action_stub,
    bind_arguments,
    build_stubs,
    check_action,
    check_manifest,
    manifest_identifiers,
    unwrap_returns,
)
from fluss_monty.models import Port, kind_of
from fluss_monty.ports import AnnotationError, signature_to_ports, structure_class_name
from fluss_monty.runner import ActionCallError, PythonFlowError, PythonFlowLimits, pack_returns
from fluss_monty.validate import SCRIPT_NAME, SourceError, check_module, find_entrypoint, type_check

TASK = "Task"
TASK_STUB = '''
class Decision:
    """What a person decided: a no does not end the script."""
    approved: bool
    answer: str | None

class Task:
    """This run."""
    async def progress(self, percent: int, message: str | None = ...) -> None: ...
    async def log(self, message: str) -> None: ...
    async def now(self) -> float:
        """Epoch seconds, recorded: a resumed run gets the same."""
        ...
    async def hold(self, message: str) -> Decision:
        """Wait for a person to decide."""
        ...
'''
TASK_SHIM = """
class _Decision:
    def __init__(self, approved, answer):
        self.approved = approved
        self.answer = answer

class _Task:
    async def progress(self, percent, message=None):
        await _host_task("progress", [percent, message])
    async def log(self, message):
        await _host_task("log", [message])
    async def now(self):
        return await _host_task("now", [])
    async def hold(self, message):
        approved, answer = await _host_task("hold", [message])
        return _Decision(approved, answer)
"""
#: Clocks a resumed run would read differently. ``monotonic`` is left alone: deadlines need it.
CLOCKS = {
    ("datetime", "now"),
    ("datetime", "utcnow"),
    ("datetime", "today"),
    ("date", "today"),
    ("time", "time"),
    ("time", "time_ns"),
}
_KWARGS = "__script_kwargs__"


@dataclasses.dataclass(frozen=True)
class Tool:
    """An action klippy may call. ``agent``: the one it runs on; a stateful action needs it."""

    entry: ManifestAction
    stateful: bool = False
    agent: str | None = None

    @property
    def alias(self) -> str:
        """What the script calls it."""
        return self.entry.alias

    @property
    def identity(self) -> str:
        """What a call of it is known by, whatever the script calls the agent."""
        return f"{self.agent}.{self.alias}" if self.agent else self.alias

    @property
    def reusable(self) -> bool:
        """Whether an earlier result still stands: nothing was changed, nothing else decides it."""
        return not self.stateful and self.entry.effect in ("NONE", "REPEATABLE")


@dataclasses.dataclass(frozen=True)
class AgentOffer:
    """An agent a script may be given. Its methods are named by the keys of its actions."""

    id: str
    app: str
    tools: Mapping[str, Tool]

    @property
    def type_name(self) -> str:
        """The class its parameter is annotated with: the app's name as a class."""
        return structure_class_name(self.app)


def agent_offer(id: str, app: str, tools: Sequence[Tool]) -> AgentOffer:
    """The agent ``id`` of ``app`` with these actions, each bound to it."""
    return AgentOffer(id, app, {t.alias: dataclasses.replace(t, agent=id) for t in tools})


class TaskApi(Protocol):
    """What of its task a script reaches. ``key`` tells a resumed run which value it had."""

    async def progress(self, percent: int, message: str | None) -> None:
        """Report how far the run got."""
        ...

    async def log(self, message: str) -> None:
        """Log a line."""
        ...

    async def now(self, key: str) -> float:
        """The time, in epoch seconds, recorded under ``key``."""
        ...

    async def hold(self, message: str, key: str) -> tuple[bool, str | None]:
        """Wait for a person to decide: approved, and what they said."""
        ...

    async def record(self, fn: Callable[[], Awaitable[Any]], key: str) -> Any:  # noqa: ANN401 -- what ``fn`` gives
        """``await fn()``, recorded under ``key``: a resumed run gets the recorded value."""
        ...


@dataclasses.dataclass
class Checked:
    """A script that was checked: its ports, which parameters are agents, or what is wrong."""

    source: str
    functions: Mapping[str, Tool]
    agents: Mapping[str, AgentOffer]
    stubs: str = ""
    args: list[Port] = dataclasses.field(default_factory=list)
    returns: list[Port] = dataclasses.field(default_factory=list)
    task: str | None = None
    problems: list[str] = dataclasses.field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether it may run."""
        return not self.problems


def _lint(module: ast.Module) -> list[str]:
    """What the type checker lets through and a run would trip over."""
    problems = []
    for node in ast.walk(module):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        owner = node.func.value
        owner_name = owner.attr if isinstance(owner, ast.Attribute) else getattr(owner, "id", None)
        if node.func.attr == "gather" and node.keywords:
            problems.append(
                f"line {node.lineno}: gather() takes no keyword arguments here; catch the error in the function you gather"
            )
        if (owner_name, node.func.attr) in CLOCKS:
            problems.append(
                f"line {node.lineno}: use `await task.now()`; a resumed run would read another time"
            )
    return problems


def _agent_types(agents: Mapping[str, AgentOffer]) -> dict[str, AgentOffer]:
    types: dict[str, AgentOffer] = {}
    for offer in agents.values():
        known = types.setdefault(offer.type_name, offer)
        if [action_stub(t.entry) for t in known.tools.values()] != [
            action_stub(t.entry) for t in offer.tools.values()
        ]:
            raise ManifestError(
                f"{known.id} and {offer.id} are both {offer.type_name}, but offer different actions"
            )
    return types


def _stubs(
    functions: Mapping[str, Tool], types: Mapping[str, AgentOffer]
) -> tuple[str, dict[str, str]]:
    entries = [tool.entry for tool in functions.values()]
    methods = [tool.entry for offer in types.values() for tool in offer.tools.values()]
    check_manifest(entries, reserved=["main", TASK, "Decision", *types])
    for entry in methods:
        check_action(entry)
        if entry.alias.startswith("_"):
            raise ManifestError(f"A method may not be called {entry.alias!r}")
    stubs, structures = build_stubs(entries, manifest_identifiers(methods))
    if clash := sorted({TASK, "Decision", *types} & set(structures)):
        raise ManifestError(f"Both a structure and an agent are called {', '.join(clash)}")
    for name, offer in types.items():
        stubs += f'\nclass {name}:\n    """An agent of {offer.app}."""\n'
        for tool in offer.tools.values():
            stub = (
                action_stub(tool.entry).replace("(", "(self, ", 1).replace("(self, )", "(self)", 1)
            )
            stubs += f"    {stub}\n"
    return stubs + TASK_STUB, structures


def _split_signature(
    function: ast.AsyncFunctionDef, types: Mapping[str, AgentOffer]
) -> tuple[ast.AsyncFunctionDef, dict[str, str], str | None]:
    """The function without its agent and task parameters, those agents' types, and the task's name."""
    plain, agents, task = copy.deepcopy(function), {}, None
    arguments = plain.args
    first_default = len(arguments.args) - len(arguments.defaults)
    keep, keep_kw, keep_kw_defaults = [], [], []
    parameters = [(a, i >= first_default, False, None) for i, a in enumerate(arguments.args)]
    parameters += [
        (a, d is not None, True, d) for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults)
    ]
    for parameter, has_default, keyword, default in parameters:
        name = parameter.annotation.id if isinstance(parameter.annotation, ast.Name) else None
        if name != TASK and name not in types:
            if keyword:
                keep_kw.append(parameter)
                keep_kw_defaults.append(default)
            else:
                keep.append(parameter)
            continue
        if has_default:
            raise SourceError(
                f"{parameter.arg!r} is bound when the script starts, so it takes no default",
                parameter.lineno,
            )
        if name == TASK:
            task = parameter.arg
        else:
            agents[parameter.arg] = name
    arguments.args, arguments.kwonlyargs, arguments.kw_defaults = keep, keep_kw, keep_kw_defaults
    return plain, agents, task


async def check_script(
    source: str,
    functions: Mapping[str, Tool],
    agents: Mapping[str, AgentOffer],
    pool: pydantic_monty.AsyncMonty,
    known: Sequence[str] = (),
) -> Checked:
    """Check ``source`` with ``functions`` in scope and ``agents`` bound to ``main``'s parameters.

    ``known`` are the agent types there are, to say of an unbound one that it is one.
    """
    checked = Checked(source, functions, agents)
    for name, tool in functions.items():
        if tool.stateful:
            checked.problems.append(
                f"{name} uses the state of its agent: call it on an agent parameter"
            )
    if checked.problems:
        return checked
    try:
        types = _agent_types(agents)
        checked.stubs, structures = _stubs(functions, types)
        module = ast.parse(source, filename=SCRIPT_NAME)
        check_module(module)
        plain, wanted, checked.task = _split_signature(find_entrypoint(module, "main"), types)
        for parameter in [*plain.args.args, *plain.args.kwonlyargs]:
            if isinstance(parameter.annotation, ast.Name) and parameter.annotation.id in known:
                raise SourceError(
                    f"{parameter.arg!r} needs an agent: name a {parameter.annotation.id} one when you run this",
                    parameter.lineno,
                )
        checked.args, checked.returns = signature_to_ports(plain, structures, module)
    except SyntaxError as error:
        checked.problems.append(f"line {error.lineno}: Syntax error: {error.msg}")
        return checked
    except (SourceError, AnnotationError, ManifestError) as error:
        line = getattr(error, "line", None)
        checked.problems.append(f"line {line}: {error}" if line else str(error))
        return checked
    for name in sorted(set(wanted) | set(agents)):
        if name not in wanted:
            checked.problems.append(f"main() has no agent parameter {name!r}")
        elif name not in agents:
            checked.problems.append(f"No agent was given for {name!r}")
        elif agents[name].type_name != wanted[name]:
            checked.problems.append(
                f"{name!r} is a {wanted[name]}, and {agents[name].id} is a {agents[name].type_name}"
            )
    checked.problems += _lint(module)
    checked.problems += [
        f"line {d.line}: {d.message}" if d.line else d.message
        for d in await type_check(source, checked.stubs, pool=pool)
    ]
    return checked


def fits(value: Any, port: Port) -> bool:  # noqa: ANN401 -- a wire value
    """Whether a wire value can be passed to ``port``."""
    if value is None:
        return port.nullable or port.default is not None
    match kind_of(port):
        case "INT":
            return isinstance(value, int) and not isinstance(value, bool)
        case "FLOAT":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        case "BOOL":
            return isinstance(value, bool)
        case "LIST":
            return isinstance(value, list) and all(fits(item, port.children[0]) for item in value)
        case "DICT":
            return isinstance(value, dict) and all(
                fits(item, port.children[0]) for item in value.values()
            )
        case _:
            return isinstance(value, str)


def argument_problems(kwargs: Mapping[str, Any], ports: Sequence[Port]) -> list[str]:
    """What is wrong with the arguments a script is started with (the sandbox does not check them)."""
    known = {port.key: port for port in ports}
    problems = [f"main() has no argument {key!r}" for key in kwargs if key not in known]
    for key, port in known.items():
        if key not in kwargs:
            if not port.nullable and port.default is None:
                problems.append(f"main() needs {key!r}")
        elif not fits(kwargs[key], port):
            problems.append(f"{key!r} does not take {kwargs[key]!r}")
    return problems


class Calls(Protocol):
    """Who makes a script's calls. ``name`` is the tool as the script spells it."""

    def begin(
        self, tool: Tool, name: str, kwargs: dict[str, Any], call_key: str
    ) -> Awaitable[Mapping[str, Any]]:
        """The script made a call: what it waits for. Decided now, from what the script knew."""
        ...

    def end(self, call_key: str, result: Mapping[str, Any] | BaseException) -> None:
        """The script is handed the result. A call it never hears of has no end."""
        ...


def _shims(checked: Checked) -> str:
    """The sandbox classes behind the agent and task parameters."""
    shims = TASK_SHIM
    for name, offer in _agent_types(checked.agents).items():
        shims += f"\nclass _Agent{name}:\n    def __init__(self, parameter):\n        self._parameter = parameter\n"
        for method in offer.tools:
            shims += f"    async def {method}(self, *args, **kwargs):\n        return await _host_agent(self._parameter, {method!r}, args, kwargs)\n"
    return shims


async def arun_script(
    checked: Checked,
    kwargs: Mapping[str, Any],
    calls: Calls,
    task: TaskApi,
    *,
    seed: str,
    pool: pydantic_monty.AsyncMonty,
    limits: PythonFlowLimits | None = None,
    print_callback: Callable[[str, str], None] | None = None,
    fatal: tuple[type[BaseException], ...] = (),
) -> dict[str, Any]:
    """Run a checked script, its results handed in the order ``task.record`` keeps.

    The clock runs on: a frozen one would stop every deadline too. A call failing with a
    ``fatal`` error ends the run where the script cannot catch it.
    """
    keys = CallKeys()

    def begin(function: str, args: Sequence[Any], given: Mapping[str, Any]) -> Started:
        if function == "_host_task":
            method, values = args
            key = keys.next(f"task.{method}", {"args": list(values)})
            return Started(key, asyncio.ensure_future(_on_task(task, method, values, key)), _handed)
        if function == "_host_agent":
            parameter, function, args, given = args
            tool, name = checked.agents[parameter].tools[function], f"{parameter}.{function}"
        else:
            tool, name = checked.functions[function], function
        bound = bind_arguments(tool.entry, tuple(args), dict(given))
        key = keys.next(tool.identity, bound)

        def finish(returns: Mapping[str, Any] | None, error: BaseException | None) -> Any:  # noqa: ANN401 -- the stub types it
            calls.end(key, error or returns or {})
            if error is not None:
                raise ActionCallError(f"{name} failed: {error}") from error
            return unwrap_returns(tool.entry, dict(returns or {}))

        return Started(key, asyncio.ensure_future(calls.begin(tool, name, bound, key)), finish)

    driver = Driver(begin, keys, task.record, fatal)
    bound = [f"{name}=_Agent{offer.type_name}({name!r})" for name, offer in checked.agents.items()]
    if checked.task:
        bound.append(f"{checked.task}=_Task()")
    entry = f"{_shims(checked)}\nawait main({', '.join([*bound, f'**{_KWARGS}'])})"
    names = dict.fromkeys(
        [*checked.functions, "_host_agent", "_host_task"], _answered_by_the_driver
    )
    printer = print_callback or (lambda _stream, _text: None)

    async with pool.checkout(
        script_name=SCRIPT_NAME,
        limits=(limits or PythonFlowLimits()).resource_limits(),
        type_check=True,
        type_check_stubs=checked.stubs,
        type_check_format="concise",
        os_policy={"random_start": {"seed": seed}, "sleep": "call_host"},
    ) as session:
        try:
            await session.feed_run(checked.source, print_callback=printer)
            paused = await session.feed_start(
                entry,
                inputs={_KWARGS: dict(kwargs)},
                external_lookup=names,
                print_callback=printer,
                skip_type_check=True,
            )
            done = await driver.drive(paused)
        except pydantic_monty.MontyError as error:
            display = getattr(error, "display", None)
            raise PythonFlowError(
                str(error), traceback=str(display()) if callable(display) else None
            ) from error
        finally:
            await driver.stop()
    return pack_returns(done.output, checked.returns)


async def _answered_by_the_driver(*_args: Any, **_kwargs: Any) -> None:  # noqa: ANN401
    """Names a host function in the sandbox; the driver answers its calls itself."""


def _handed(value: Any, error: BaseException | None) -> Any:  # noqa: ANN401
    if error is not None:
        raise error
    return value


async def _on_task(task: TaskApi, method: str, args: Sequence[Any], key: str) -> Any:  # noqa: ANN401
    match method:
        case "progress":
            return await task.progress(*args)
        case "log":
            return await task.log(*args)
        case "now":
            return await task.now(key)
        case "hold":
            return list(await task.hold(args[0], key))
    raise AttributeError(method)
