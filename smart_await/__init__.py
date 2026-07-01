"""Auto-await coroutine results in the IPython REPL.

Loading this extension (``%load_ext smart_await``) rewrites each input cell so that
expressions which evaluate to an awaitable (a coroutine or any object exposing
``__await__``) are awaited automatically:

- calls:               ``foo()``        -> awaited if ``foo()`` returns an awaitable
- subscript reads:     ``a[0]``         -> awaited if ``a.__getitem__`` returns an awaitable
- subscript assigns:   ``a[0] = 7``     -> routed to ``a.setindex(0, 7)`` (awaited) when ``a``
                                           exposes an async ``setindex``; otherwise a normal
                                           ``a[0] = 7``

Wrap any call in ``...( )`` to opt out and get the raw (un-awaited) value, e.g. ``...(foo())``.

The cell is left untouched when it already uses ``await``/``async`` constructs.
"""

import ast
import builtins
import inspect
import warnings
from functools import partial
from typing import Any

from IPython.core.interactiveshell import InteractiveShell


__version__ = "0.3.0"
__all__ = ["load_ipython_extension"]


def _maybe_await(ip: InteractiveShell, obj: object) -> object:
    """Await ``obj`` on the shell's loop runner if it is awaitable, else return it unchanged.

    Covers plain coroutines as well as any object exposing ``__await__`` (custom awaitables,
    futures, lazy proxies that resolve via ``await``), so the REPL transparently resolves them.
    """
    if inspect.isawaitable(obj):
        return ip.loop_runner(obj)
    return obj


def _setitem(ip: InteractiveShell, target: Any, key: object, value: object) -> None:
    """Backing for rewritten ``target[key] = value``.

    Objects whose ``__setitem__`` can't be awaited may instead expose an async ``setindex``.
    Route through it (awaited) when present; otherwise fall back to normal item assignment so
    dicts/lists/etc. are unaffected.
    """
    setindex = getattr(target, "setindex", None)
    if setindex is None:
        target[key] = value
        return
    _maybe_await(ip, setindex(key, value))


class _SmartAwaitTransformer(ast.NodeTransformer):
    def __init__(self, ip: InteractiveShell) -> None:
        super().__init__()
        self.ip: InteractiveShell = ip

    def visit_Module(self, node: ast.Module) -> ast.Module:
        # Only transform cells that don't already use async constructs (await / async for / ...).
        unparsed = ast.unparse(node)
        if not self.ip.should_run_async(unparsed, transformed_cell=unparsed):
            self.generic_visit(node)
            ast.fix_missing_locations(node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        match node:
            # Skip anything inside `...(<expr>)` (explicit opt-out).
            case ast.Call(ast.Constant(value=builtins.Ellipsis), args=[inner]):
                return inner

        visited_node = self.generic_visit(node)
        assert isinstance(visited_node, ast.expr)
        return ast.Call(func=ast.Name(_maybe_await.__name__, ctx=ast.Load()), args=[visited_node], keywords=[])

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        visited_node = self.generic_visit(node)
        assert isinstance(visited_node, ast.expr)
        # Only reads yield a (possibly awaitable) value; never wrap an assignment/deletion target.
        if not isinstance(node.ctx, ast.Load):
            return visited_node
        return ast.Call(func=ast.Name(_maybe_await.__name__, ctx=ast.Load()), args=[visited_node], keywords=[])

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        visited_node = self.generic_visit(node)
        assert isinstance(visited_node, ast.expr)
        # Only reads yield a (possibly awaitable) value; never wrap an assignment/deletion target.
        # Supports objects that dispatch attribute access to a coroutine (e.g. dynamic proxies).
        if not isinstance(node.ctx, ast.Load):
            return visited_node
        return ast.Call(func=ast.Name(_maybe_await.__name__, ctx=ast.Load()), args=[visited_node], keywords=[])

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        visited_node = self.generic_visit(node)
        assert isinstance(visited_node, ast.Assign)
        # Rewrite `target[key] = value` into `_setitem(target, key, value)` so subscript assignment
        # can be awaited. Only the simple single-target, non-slice form is rewritten; everything
        # else (plain names, tuples, slices) is left as-is.
        match visited_node.targets:
            case [ast.Subscript(value=target, slice=key, ctx=ast.Store())] if not isinstance(key, ast.Slice):
                return ast.Expr(
                    value=ast.Call(
                        func=ast.Name(_setitem.__name__, ctx=ast.Load()),
                        args=[target, key, visited_node.value],
                        keywords=[],
                    )
                )
        return visited_node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        # Don't descend into `async def`s; they manage their own awaiting.
        return node


def load_ipython_extension(ip: InteractiveShell) -> None:
    """Load the extension: register the helpers and the AST transformer."""
    ip.user_ns_hidden[_maybe_await.__name__] = ip.user_ns[_maybe_await.__name__] = partial(_maybe_await, ip)
    ip.user_ns_hidden[_setitem.__name__] = ip.user_ns[_setitem.__name__] = partial(_setitem, ip)
    ip.ast_transformers.append(_SmartAwaitTransformer(ip))
    warnings.filterwarnings("ignore", message=r"'ellipsis' object is not callable", category=SyntaxWarning)
