import ast
import asyncio

import pytest
from IPython.core.interactiveshell import InteractiveShell

import smart_await


@pytest.fixture
def ip() -> InteractiveShell:
    shell = InteractiveShell.instance()
    # Drive top-level awaits synchronously to completion for the tests.
    shell.loop_runner = lambda coro: asyncio.new_event_loop().run_until_complete(coro)
    # Reset any transformers/namespace left by a previous test.
    shell.ast_transformers = [t for t in shell.ast_transformers if type(t).__name__ != "_SmartAwaitTransformer"]
    smart_await.load_ipython_extension(shell)
    return shell


def _rewrite(ip: InteractiveShell, src: str) -> str:
    tree = ast.parse(src)
    for transformer in ip.ast_transformers:
        tree = transformer.visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


class FakeSym:
    """Minimal async-symbol stand-in: coroutine __getitem__, async setindex, un-awaitable __setitem__."""

    def __init__(self) -> None:
        self.store: dict = {}

    def __getitem__(self, index):
        async def _get():
            return self.store.get(index)

        return _get()

    async def setindex(self, index, value) -> None:
        self.store[index] = value

    def __setitem__(self, index, value) -> None:
        raise TypeError("use setindex")


def test_call_is_wrapped(ip: InteractiveShell) -> None:
    assert _rewrite(ip, "foo()") == "_maybe_await(foo())"


def test_subscript_read_is_wrapped(ip: InteractiveShell) -> None:
    assert _rewrite(ip, "a[0]") == "_maybe_await(a[0])"


def test_attribute_read_is_wrapped(ip: InteractiveShell) -> None:
    assert _rewrite(ip, "a.length") == "_maybe_await(a.length)"


def test_subscript_assign_is_rewritten(ip: InteractiveShell) -> None:
    assert _rewrite(ip, "a[0] = 7") == "_setitem(a, 0, 7)"


def test_plain_assign_untouched(ip: InteractiveShell) -> None:
    assert _rewrite(ip, "x = 9") == "x = 9"


def test_slice_assign_untouched(ip: InteractiveShell) -> None:
    assert _rewrite(ip, "a[1:2] = 3") == "a[1:2] = 3"


def test_ellipsis_opt_out(ip: InteractiveShell) -> None:
    assert _rewrite(ip, "...(foo())") == "foo()"


def test_call_auto_awaited(ip: InteractiveShell) -> None:
    async def foo():
        return 42

    ip.user_ns["foo"] = foo
    assert ip.run_cell("foo()").result == 42


def test_subscript_read_auto_awaited(ip: InteractiveShell) -> None:
    a = FakeSym()
    a.store[0] = "hello"
    ip.user_ns["a"] = a
    assert ip.run_cell("a[0]").result == "hello"


def test_subscript_assign_routes_to_setindex(ip: InteractiveShell) -> None:
    a = FakeSym()
    ip.user_ns["a"] = a
    assert ip.run_cell("a[0] = 7").success
    assert a.store == {0: 7}


def test_attribute_auto_awaited(ip: InteractiveShell) -> None:
    class Proxy:
        def __getattr__(self, name):
            async def _resolve():
                return f"resolved:{name}"

            return _resolve()

    ip.user_ns["a"] = Proxy()
    assert ip.run_cell("a.length").result == "resolved:length"


class Lazy:
    """A non-coroutine awaitable (exposes __await__), like rpcclient's LazySymbol."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __await__(self):
        async def _resolve():
            return f"sym:{self.name}"

        return _resolve().__await__()


def test_subscript_returns_custom_awaitable_auto_awaited(ip: InteractiveShell) -> None:
    class Jar:
        def __getitem__(self, name):
            return Lazy(name)

    ip.user_ns["symbols"] = Jar()
    assert ip.run_cell("symbols['errno']").result == "sym:errno"


def test_attribute_returns_custom_awaitable_auto_awaited(ip: InteractiveShell) -> None:
    class Jar:
        def __getattr__(self, name):
            return Lazy(name)

    ip.user_ns["symbols"] = Jar()
    assert ip.run_cell("symbols.errno").result == "sym:errno"


def test_dict_assign_unaffected(ip: InteractiveShell) -> None:
    ip.user_ns["d"] = {}
    assert ip.run_cell("d['k'] = 5").success
    assert ip.user_ns["d"] == {"k": 5}


def test_ellipsis_returns_raw_coroutine(ip: InteractiveShell) -> None:
    async def foo():
        return 1

    ip.user_ns["foo"] = foo
    result = ip.run_cell("...(foo())").result
    assert asyncio.iscoroutine(result)
    result.close()
