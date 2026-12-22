"""Utility functions used internally.

These are not exposed to the public API.
"""

import contextlib
import functools
import hashlib
import inspect
import os
import platform
import sys
import tempfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from zea import log


def find_key(dictionary, contains, case_sensitive=False):
    """Find key in dictionary that contains partly the string `contains`

    Args:
        dictionary (dict): Dictionary to find key in.
        contains (str): String which the key should contain.
        case_sensitive (bool, optional): Whether the search is case sensitive.
            Defaults to False.

    Returns:
        str: the key of the dictionary that contains the query string.

    Raises:
        TypeError: if not all keys are strings.
        KeyError: if no key is found containing the query string.
    """
    # Assert that all keys are strings
    if not all(isinstance(k, str) for k in dictionary.keys()):
        raise TypeError("All keys must be strings.")

    if case_sensitive:
        key = [k for k in dictionary.keys() if contains in k]
    else:
        key = [k for k in dictionary.keys() if contains.lower() in k.lower()]

    if len(key) == 0:
        raise KeyError(f"Key containing '{contains}' not found in dictionary.")

    return key[0]


def find_first_nonzero_index(arr, axis, invalid_val=-1):
    """
    Find the index of the first non-zero element along a specified axis in a NumPy array.

    Args:
        arr (numpy.ndarray): The input array to search for the first non-zero element.
        axis (int): The axis along which to perform the search.
        invalid_val (int, optional): The value to assign to elements where no
            non-zero values are found along the axis.

    Returns:
        numpy.ndarray: An array of indices where the first non-zero element
            occurs along the specified axis. Elements with no non-zero values along
            the axis are replaced with the 'invalid_val'.

    """
    nonzero_mask = arr != 0
    return np.where(nonzero_mask.any(axis=axis), nonzero_mask.argmax(axis=axis), invalid_val)


def first_not_none_item(arr):
    """
    Finds and returns the first non-None item in the given array.

    Args:
        arr (list): The input array.

    Returns:
        The first non-None item found in the array, or None if no such item exists.
    """
    non_none_items = [item for item in arr if item is not None]
    return non_none_items[0] if non_none_items else None


_deprecation_call_sites = set()


def warn_deprecated(message, stacklevel=1):
    """Report a deprecation as a :class:`DeprecationWarning` and with :func:`zea.log.deprecated`.

    The log message is shown once per call site, so deprecated calls in a loop log once.

    Args:
        message (str): The message.
        stacklevel (int): Which frame made the deprecated call, as in :func:`warnings.warn`:
            1 is the caller of this function, 2 its caller, and so on.
    """
    warnings.warn(message, DeprecationWarning, stacklevel=stacklevel + 1)
    if log._warnings_suppressed.get():
        return  # don't use up the call site while the log is muted
    frame = sys._getframe(1)
    # Walk up to the requested frame, stopping at the outermost one if the stack is shallower.
    for _ in range(stacklevel - 1):
        if frame.f_back is None:
            break
        frame = frame.f_back
    call_site = (message, frame.f_code.co_filename, frame.f_lineno)
    if call_site not in _deprecation_call_sites:
        _deprecation_call_sites.add(call_site)
        log.deprecated(message)


def deprecated_alias(value, old_value, old, new, caller):
    """Map the deprecated keyword argument ``old`` onto its replacement ``new``.

    Args:
        value: The value passed as ``new``.
        old_value: The value passed as ``old``.
        old (str): The deprecated argument name.
        new (str): The name of its replacement.
        caller (str): The name of the function, for the messages.

    Returns:
        ``old_value`` (with a deprecation warning) when given, else ``value``.

    Raises:
        TypeError: If both ``old`` and ``new`` are given.
    """
    if old_value is None:
        return value
    if value is not None:
        raise TypeError(f"{caller}() got both {new!r} and its deprecated alias {old!r}.")
    warn_deprecated(f"{caller}({old}=...) is deprecated, use {new}=... instead.", stacklevel=3)
    return old_value


class _DeprecatedProperty(property):
    """A property that reports a deprecation on every get, set and delete."""

    message = ""

    def __get__(self, obj, objtype=None):
        if obj is not None:
            warn_deprecated(self.message, stacklevel=2)
        return super().__get__(obj, objtype)

    def __set__(self, obj, value):
        warn_deprecated(self.message, stacklevel=2)
        super().__set__(obj, value)

    def __delete__(self, obj):
        warn_deprecated(self.message, stacklevel=2)
        super().__delete__(obj)

    # property.getter/setter/deleter return a copy; keep the message on it.
    def getter(self, fget):
        return self._keep_message(super().getter(fget))

    def setter(self, fset):
        return self._keep_message(super().setter(fset))

    def deleter(self, fdel):
        return self._keep_message(super().deleter(fdel))

    def _keep_message(self, prop):
        prop.message = self.message
        return prop


def _deprecated(message, /):
    """Mark a function, method, class or property as deprecated.

    Using it reports a :class:`DeprecationWarning` and logs the message once per call site,
    see :func:`warn_deprecated`. Type checkers see :func:`typing_extensions.deprecated`
    (PEP 702), so editors flag uses of deprecated functions and classes.

    Args:
        message (str): What to use instead, e.g. ``"Use new_function instead."``.

    Returns:
        callable: The decorator.

    Example:
        >>> from zea.internal.utils import deprecated
        >>> @deprecated("Use new_function instead.")
        ... def old_function():
        ...     return "old"

        >>> class MyClass:
        ...     def __init__(self):
        ...         self.new_attribute = "value"
        ...
        ...     @deprecated("Use new_attribute instead.")
        ...     @property
        ...     def old_attribute(self):
        ...         return self.new_attribute
        ...
        ...     @old_attribute.setter
        ...     def old_attribute(self, value):
        ...         self.new_attribute = value

        >>> old_function()
        'old'
        >>> obj = MyClass()
        >>> obj.old_attribute = "new"
        >>> obj.new_attribute
        'new'
    """

    def decorator(item):
        if isinstance(item, property):
            prop = _DeprecatedProperty(item.fget, item.fset, item.fdel, item.__doc__)
            prop.message = f"{item.fget.__qualname__} is deprecated. {message}"
            return prop

        if not callable(item):
            raise TypeError(
                "@deprecated can only be applied to functions, methods, classes or properties."
            )
        full_message = f"{item.__qualname__} is deprecated. {message}"

        if isinstance(item, type):
            if item.__init__ is not object.__init__:
                # Wrap __init__, so copying and unpickling (which skip __init__) don't warn.
                original_init = item.__init__

                @functools.wraps(original_init)
                def __init__(self, *args, **kwargs):
                    warn_deprecated(full_message, stacklevel=2)
                    original_init(self, *args, **kwargs)

                __init__.__signature__ = inspect.signature(original_init)  # ty: ignore[missing-attribute]
                item.__init__ = __init__
            else:
                # Classes that inherit object.__init__ (e.g. tuple subclasses) take their
                # arguments in __new__; wrap it, as typing_extensions.deprecated does.
                original_new = item.__new__

                @functools.wraps(original_new)
                def __new__(cls, /, *args, **kwargs):
                    warn_deprecated(full_message, stacklevel=2)
                    if original_new is not object.__new__:
                        return original_new(cls, *args, **kwargs)
                    if cls.__init__ is object.__init__ and (args or kwargs):
                        raise TypeError(f"{cls.__name__}() takes no arguments")
                    return original_new(cls)

                item.__new__ = staticmethod(__new__)
            item.__deprecated__ = full_message
            return item

        @functools.wraps(item)
        def wrapper(*args, **kwargs):
            warn_deprecated(full_message, stacklevel=2)
            return item(*args, **kwargs)

        # Keep the real signature for introspection, e.g. keras.Operation's get_config.
        wrapper.__signature__ = inspect.signature(item)  # ty: ignore[missing-attribute]
        wrapper.__deprecated__ = full_message  # ty: ignore[missing-attribute]
        return wrapper

    return decorator


if TYPE_CHECKING:
    from typing_extensions import deprecated
else:
    deprecated = _deprecated


@contextlib.contextmanager
def atomic_write(path, suffix=None):
    """Write to a temporary file and move it into place only once it is complete.

    Readers of `path` never observe a half-written file, and a failed write leaves any
    existing `path` untouched instead of replacing it with a truncated one. The
    temporary file is created next to the destination so that it lives on the same
    filesystem, which is what makes the final move atomic.

    Args:
        path (str, Path): Destination path. Its parent directory must already exist.
        suffix (str, optional): Suffix of the temporary file. Writers that pick their
            format from the extension (h5py, PIL, ...) need this to match the
            destination. Defaults to the suffix of `path`.

    Yields:
        Path: Temporary path to write to. It exists (empty) when the block starts.

    Example:
        .. code-block:: python

            with atomic_write(path) as tmp:
                tmp.write_bytes(data)

    """
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.tmp-",
        suffix=path.suffix if suffix is None else suffix,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        yield tmp_path
        os.replace(tmp_path, path)
    except BaseException:
        # Includes KeyboardInterrupt/SystemExit: clean up the partial temp file.
        tmp_path.unlink(missing_ok=True)
        raise


def load_json_cache(path, max_age: float):
    """The JSON stored at `path` by :func:`store_json_cache`, or ``None`` if it is missing,
    unreadable or older than `max_age` seconds."""
    import json
    import time

    path = Path(path)
    try:
        if time.time() - path.stat().st_mtime >= max_age:
            return None
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def store_json_cache(path, data) -> None:
    """Store `data` as JSON at `path`, readable only by this user, for
    :func:`load_json_cache`. A failure is logged, not raised: the cache is optional."""
    import json

    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # atomic_write goes through mkstemp, so the file is private to this user (0600).
        with atomic_write(path, suffix=".part") as tmp:
            tmp.write_text(json.dumps(data))
    except OSError as exc:
        log.debug(f"Could not write the cache file {path}: {exc}")


def calculate_file_hash(file_path, omit_line_str=None):
    """Calculates the hash of a file.

    Args:
        file_path (str): Path to file.
        omit_line_str (str, optional): If this string is found in a line, the line will
            be omitted when calculating the hash. This is useful for example
            when the file contains the hash itself.

    Returns:
        str: The hash of the file.

    """
    hash_object = hashlib.sha256()
    with open(file_path, "rb") as f:
        for line in f:
            if omit_line_str is not None and omit_line_str.encode() in line:
                continue
            hash_object.update(line)
    return hash_object.hexdigest()


def check_architecture():
    """Checks the architecture of the system."""
    return platform.uname()[-1]


def get_function_args(func):
    """Get the names of the arguments of a function."""
    sig = inspect.signature(func)
    return tuple(sig.parameters)


def fn_requires_argument(fn, arg_name):
    """Returns True if the function requires the argument 'arg_name'."""
    params = get_function_args(fn)
    return arg_name in params


def keep_trying(fn, args=None, required_set=None):
    """Keep trying to run a function until it succeeds.

    Args:
        fn (callable): Function to run.
        args (dict, optional): Arguments to pass to function.
        required_set (set, optional): Set of required outputs.
            If output is not in required_set, function will be rerun.

    Returns:
        Any: The output of the function if successful.

    """
    while True:
        try:
            out = fn(**args) if args is not None else fn()
            if required_set is not None:
                assert out is not None
                assert out in required_set, f"Output {out} not in {required_set}"
            return out
        except Exception as e:
            log.warning(f"Function {fn.__name__} failed with error: {e}. Retrying...")


def reduce_to_signature(func, kwargs):
    """Reduce the kwargs to the signature of the function."""
    # Retrieve the argument names of the function
    sig = inspect.signature(func)

    # Filter out the arguments that are not part of the function
    reduced_params = {key: kwargs[key] for key in sig.parameters if key in kwargs}

    return reduced_params
