"""Scripts with agent parameters and a ``Task``: what is refused before a run, and what a run keys."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from types import SimpleNamespace
from typing import Any

import pydantic_monty
import pytest
import pytest_asyncio

from fluss_monty import ManifestAction, Port, PortKind, PythonFlowLimits
from fluss_monty.agents import Tool, agent_offer, argument_problems, arun_script, check_script

IMAGE = "@mikro/image"


def tool(
    alias: str, args: list[Port], returns: list[Port], effect: str = "NONE", stateful: bool = False
) -> Tool:
    return Tool(
        ManifestAction(
            alias=alias,
            action=SimpleNamespace(hash=f"h-{alias}", kind="FUNCTION", args=args, returns=returns),
            effect=effect,
        ),
        stateful,
    )


image = Port(key="image", kind=PortKind.STRUCTURE, identifier=IMAGE)
MEASURE = tool("measure", [image], [Port(key="count", kind=PortKind.INT)])
SNAP = tool(
    "snap", [], [Port(key="return0", kind=PortKind.STRUCTURE, identifier=IMAGE)], stateful=True
)
MOVE = tool("move", [Port(key="x", kind=PortKind.FLOAT)], [], "REPEATABLE", stateful=True)
SCOPES = {
    "scope-1": agent_offer("scope-1", "openuc", [SNAP, MOVE]),
    "scope-2": agent_offer("scope-2", "openuc", [SNAP, MOVE]),
}
ROBOT = agent_offer(
    "robot-1",
    "ot2",
    [tool("dispense", [Port(key="ul", kind=PortKind.FLOAT)], [], "IRREVERSIBLE", stateful=True)],
)


class Lab:
    """Calls answered at once, and a task that records in a dict."""

    def __init__(self, fail: Callable[[str], BaseException | None] = lambda key: None) -> None:
        self.fail, self.keys, self.recorded = fail, list[str](), dict[str, Any]()

    def begin(
        self, tool: Tool, name: str, kwargs: dict[str, Any], call_key: str
    ) -> Awaitable[Mapping[str, Any]]:
        self.keys.append(call_key)

        async def run() -> Mapping[str, Any]:
            if error := self.fail(call_key):
                raise error
            return (
                {"return0": f"{call_key}-pic"}
                if tool.alias == "snap"
                else {"count": 3}
                if tool.alias == "measure"
                else {}
            )

        return run()

    def end(self, call_key: str, result: Mapping[str, Any] | BaseException) -> None:
        pass

    async def progress(self, percent: int, message: str | None) -> None:
        pass

    async def log(self, message: str) -> None:
        pass

    async def now(self, key: str) -> float:
        return 1.0

    async def hold(self, message: str, key: str) -> tuple[bool, str | None]:
        return True, None

    async def record(self, fn: Callable[[], Awaitable[Any]], key: str) -> Any:
        if key not in self.recorded:
            self.recorded[key] = await fn()
        return self.recorded[key]


@pytest_asyncio.fixture
async def pool() -> Any:
    async with pydantic_monty.AsyncMonty(min_processes=1, max_processes=2) as pool:
        yield pool


def script(body: str, signature: str = "", returns: str = "None") -> str:
    lines = "\n".join(f"    {line}" for line in body.strip("\n").splitlines())
    return f"import asyncio\n\n\nasync def main({signature}) -> {returns}:\n{lines}\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "agents", "says"),
    [
        (script("await measure(maks)", "image: MikroImage"), {}, "line 5"),
        (script("await erase_everything()"), {}, "erase_everything"),
        (script("await measure('123')"), {}, "MikroImage"),
        ("async def main(image) -> None:\n    pass\n", {}, "needs a type annotation"),
        ("print('hi')\n", {}, "module level"),
        (
            script("await scope.snap()", "scope: Openuc"),
            {},
            "'scope' needs an agent: name a Openuc one",
        ),
        (script("await scope.snap()", "scope: Openuc"), {"scope": ROBOT}, "name a Openuc one"),
        (
            script("await scope.snap()", "scope: Openuc"),
            {"scope": SCOPES["scope-1"], "robot": ROBOT},
            "no agent parameter 'robot'",
        ),
        (
            script("await scope.move('far')", "scope: Openuc"),
            {"scope": SCOPES["scope-1"]},
            "line 5",
        ),
        (
            script("await _host_agent('scope', 'snap', [], {})", "scope: Openuc"),
            {"scope": SCOPES["scope-1"]},
            "_host_agent",
        ),
        (
            script(
                "await asyncio.gather(measure(image), return_exceptions=True)", "image: MikroImage"
            ),
            {},
            "no keyword arguments",
        ),
        (script("import time\nprint(time.time())"), {}, "task.now()"),
    ],
)
async def test_a_wrong_script_is_refused(
    pool: pydantic_monty.AsyncMonty, source: str, agents: dict[str, Any], says: str
) -> None:
    checked = await check_script(source, {"measure": MEASURE}, agents, pool, ["Openuc", "Ot2"])
    assert not checked.ok and says in "\n".join(checked.problems), checked.problems


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"image": None},
        {"image": 5},
        {"image": "i", "n": True},
        {"image": "i", "x": 1},
        {"image": "i", "tags": ["a", 1]},
    ],
)
def test_wrong_arguments_are_said(kwargs: dict[str, Any]) -> None:
    ports = [
        image,
        Port(key="n", kind=PortKind.INT, default=1),
        Port(
            key="tags",
            kind=PortKind.LIST,
            nullable=True,
            children=(Port(key="...", kind=PortKind.STRING),),
        ),
    ]
    assert argument_problems(kwargs, ports)


@pytest.mark.asyncio
async def test_a_call_is_known_by_its_agent(pool: pydantic_monty.AsyncMonty) -> None:
    """Else a resumed run could trade the pictures of two scopes that snapped at once."""
    source = script(
        "return list(await asyncio.gather(left.snap(), right.snap()))",
        "left: Openuc, right: Openuc",
        "list[MikroImage]",
    )
    checked = await check_script(
        source, {}, {"left": SCOPES["scope-1"], "right": SCOPES["scope-2"]}, pool
    )
    assert checked.ok, checked.problems
    lab = Lab()
    returns = await arun_script(checked, {}, lab, lab, seed="s", pool=pool)
    assert sorted(key.split(":")[0] for key in lab.keys) == ["scope-1.snap", "scope-2.snap"]
    assert returns["return0"][0].startswith("scope-1.snap")


@pytest.mark.asyncio
async def test_a_deadline_passes(pool: pydantic_monty.AsyncMonty) -> None:
    source = script(
        "import time\nend = time.monotonic() + 0.2\nwhile time.monotonic() < end:\n    await asyncio.sleep(0.05)"
    )
    checked = await check_script(source, {}, {}, pool)
    lab = Lab()
    await asyncio.wait_for(
        arun_script(
            checked, {}, lab, lab, seed="s", pool=pool, limits=PythonFlowLimits(max_suspensions=50)
        ),
        5,
    )


class LeftThePath(Exception):
    pass


@pytest.mark.asyncio
async def test_a_fatal_error_cannot_be_caught(pool: pydantic_monty.AsyncMonty) -> None:
    source = script(
        "try:\n    await measure(image)\nexcept Exception:\n    pass", "image: MikroImage"
    )
    checked = await check_script(source, {"measure": MEASURE}, {}, pool)
    lab = Lab(fail=lambda key: LeftThePath(key))
    with pytest.raises(LeftThePath):
        await arun_script(
            checked, {"image": "a"}, lab, lab, seed="s", pool=pool, fatal=(LeftThePath,)
        )
