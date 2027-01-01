"""Compatibility-aware call boundary for plugin slash-command handlers."""

from __future__ import annotations

import inspect
from types import FunctionType
from typing import Any, Callable
from weakref import WeakSet

from hermes_sdk.invocation import CommandCaller

_KEYWORD_KINDS = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
# Named explicitly, never through ``**kwargs``: issuing it captures the whole conversation.
SIDE_QUESTION_TOKEN = "side_question_token"
_CALLER = "_trusted_caller"
_SDK_COMMAND_WRAPPERS: WeakSet[Callable] = WeakSet()


def mark_sdk_command_wrapper(wrapper: Callable) -> Callable:
    """Record the identity of a host-created SDK wrapper or its isolated proxy."""
    _SDK_COMMAND_WRAPPERS.add(wrapper)
    return wrapper


def is_sdk_command_wrapper(handler: Callable) -> bool:
    return type(handler) is FunctionType and handler in _SDK_COMMAND_WRAPPERS


def invoke_plugin_command(handler: Callable, raw_args: str, *, session_agent: Any = None, **context: Any) -> Any:
    """Call *handler* once with *raw_args* plus the *context* keywords it declares.

    Every surface passes the same context (``source``, ``session_id``, ``session_key``,
    ``platform``); a handler opts in by naming any of them as keyword-capable parameters, or
    takes them all with ``**kwargs``. Legacy ``fn(raw_args)`` handlers and opaque signatures keep
    the one-argument call. Handler exceptions propagate; they are never retried as a legacy call.

    A handler that names ``side_question_token`` gets a lease on *session_agent* (the session's
    live agent, or None) for ``ctx.side_question`` / ``ctx.fork_session``
    (:func:`agent.side_question_lease.issue_command_token`), or None when there is nothing to lease.
    """
    return invoke_bound_plugin_command(handler, raw_args, None, session_agent=session_agent, **context)


def invoke_bound_plugin_command(handler: Callable, raw_args: str, caller: CommandCaller | None, /,
                                *, session_agent: Any = None, **context: Any) -> Any:
    """Host dispatch only. Provenance is separate from the legacy context mapping."""
    sdk_wrapper = is_sdk_command_wrapper(handler)
    if sdk_wrapper:
        context.pop(_CALLER, None)
    try:
        parameters = list(inspect.signature(handler).parameters.values())
    except (TypeError, ValueError):
        return handler(raw_args)
    # The first positional parameter receives raw_args whatever its name (``def h(source, **kw)``
    # must not get ``source`` twice).
    if parameters and parameters[0].kind is not inspect.Parameter.KEYWORD_ONLY:
        if parameters[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
            context = {k: v for k, v in context.items() if k != parameters[0].name}
        parameters = parameters[1:]
    accepted = {p.name for p in parameters if p.kind in _KEYWORD_KINDS}
    if sdk_wrapper and caller is not None and _CALLER in accepted:
        context[_CALLER] = caller
    if SIDE_QUESTION_TOKEN in accepted:
        from agent.side_question_lease import issue_command_token
        context[SIDE_QUESTION_TOKEN] = None if session_agent is None else issue_command_token(session_agent)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
        return handler(raw_args, **context)
    return handler(raw_args, **{k: v for k, v in context.items() if k in accepted})
