import inspect
from itertools import chain
from typing import Callable, get_type_hints, Union
from types import UnionType


class Dispatcher:
    """
    Helpere class to define a series of multiple dispatch functions (``_mix``, ``_multiply``, etc.)
    on the Array object.

    Attributes:
        functions (dict): A dictionary to store functions with their type signatures.
        symmetry (tuple): A tuple to store symmetrical permutations of arguments
    """

    def __init__(self, function_name: str, symmetry=()):
        """
        Initialize the Dispatcher with optional symmetry.

        Args:
            function_name (str): The name of the function to dispatch.
            symmetry (tuple): Optional symmetrical permutations of arguments.
                When present, this indicates that the function will have the same results when the arguments are swapped.
                This argument holds a tuple of tuples that represent permutations of the arguments.
                These permutations give the 0-based indices of the arguments, in their new order.
                For example, ((1,0)) indicates that f(a,b) = f(b,a), and
                ((2,3,0,1)) indicates that f(alpha,a,b,beta,out=out) = f(alpha,beta,a,b,out=out).
        """
        self.functions = {}
        self.symmetry = symmetry
        self.signature = None
        self.keywords = ()
        self.name = function_name
        if function_name in _dispatchers:
            raise KeyError(f"A dispatcher for  '{function_name}' already exists.")
        _dispatchers[function_name] = self

    def list_signatures(self) -> str:
        """List the signatures of the registered functions."""
        sigs = ""
        for sig, fun in self.functions.items():
            sigs += f"{self.name}("
            sigs += ", ".join(arg.__name__ for arg in sig)
            sigs += ")\n"
        return sigs

    def register(self, func: Callable):
        """
        Register a function with the dispatcher.

        All arguments must either be positional or keyword only (use ``, /, *`` in the signature).
        The function must have the same number of positional arguments as any previously registered function,
        and the keyword-only arguments must have the same names.

        Args:
            func (Callable): The function to register.

        Raises:
            ValueError: If a function with the same signature is already registered,
                or if the signature is incompatible with that of a previously registered function.
        """

        signature = inspect.signature(func)
        # Check if all arguments are either positional or keyword only
        if any(p.kind != p.POSITIONAL_ONLY and p.kind != p.KEYWORD_ONLY for p in signature.parameters.values()):
            raise ValueError(f"All arguments must either be position only or keyword only\n{_line(func)}")

        if self.signature is None:
            self.signature = signature
            self.keywords = tuple(p.name for p in signature.parameters.values() if p.kind == p.KEYWORD_ONLY)

        arguments = list(signature.parameters.values())
        self._register(arguments, func, require_unique=True)

    def _register(self, arguments: list, func: Callable, require_unique: bool):
        # Recursively register union types
        for i, p in enumerate(arguments):
            if isinstance(p.annotation, UnionType):
                for utype in p.annotation.__args__:
                    arguments[i] = p.replace(annotation=utype)
                    self._register(arguments, func, require_unique=False)
                arguments[i] = p
                return  # only loop over the first non-UnionType parameter

        # If a signature was already registered, check if the new signature is compatible
        if len(arguments) != len(self.signature.parameters) or any(
            p1.kind != p2.kind or p1.name != p2.name for p1, p2 in zip(self.signature.parameters.values(), arguments)
        ):
            raise ValueError(
                f"Function signature does not match previously registered function.\n"
                f"First definition {_line(func)}\n"
                f"Previous definition {_line(next(iter(self.functions.values())))}"
            )

        # Construct a hashable signature object from the types of the arguments
        signature_key = tuple(p.annotation for p in arguments)
        if signature_key not in self.functions or func.__name__ != "func_swapped":
            self.functions[signature_key] = func
        elif self.functions[signature_key] is func:
            return  # ok, this is the same function that was already registered (todo: does this happen?)
        elif not require_unique:
            return  # ok, we are parsing a function with union types. If for some combinations a function was already registered, keep the original one.
        else:
            def1 = self.functions[signature_key].__code__
            def2 = func.__code__  # noqa
            raise ValueError(
                f"""
                Function with signature {signature_key} already registered.
                First definition {def1.co_filename}:{def1.co_firstlineno}
                Second definition {def2.co_filename}:{def2.co_firstlineno}."""
            )

        # also register the versions with the arguments swapped
        # only register if not already present (which is the case if the signature is symmetric)
        for perm in self.symmetry:
            s = tuple(signature_key[p] for p in perm)
            if len(s) != len(signature_key):
                raise ValueError(
                    "Symmetry permutation must have the same length as the signature, including keyword-only arguments"
                )
            if s not in self.functions:
                f = func  # capture 'func' in closure
                sk = signature_key  # capture 'signature_key' in closure
                pe = perm  # capture 'perm' in closure

                def func_swapped(*args, **kwargs):
                    args = [args[p] for p in pe]
                    return f(*args, **kwargs)

                self.functions[s] = func_swapped

    def __call__(self, *args, **kwargs):
        """Look up the matching function for this set of argument types and call it.

        The lookup is based on the types of the arguments, not the values.
        If the signature is not in the functions dict, ``lookup`` is called to find the closest match, and
        the match is cached in the dict for future calls.

        Args:
            *args: Positional arguments for the function.
            **kwargs: Keyword arguments for the function.

        Returns:
            The result of the called function.

        Raises:
            NotImplementedError: If no function is found for the given signature.
        """
        try:
            signature_key = tuple(type(arg) for arg in args) + tuple(kwargs[keyword] for keyword in self.keywords)
        except KeyError as e:
            raise ValueError(f"Missing keyword argument {e}")
        try:
            func = self.functions[signature_key]
        except KeyError:
            func = self.lookup(*args, **kwargs)
        return func(*args, **kwargs)

    def lookup(self, *args, **kwargs) -> Callable:
        """
        Lookup the most specific function for the given signature.

        This function scans all registered functions to see if they match the signature in the sense
        that all arguments of the signature are ``issubclass`` of the arguments of the registered function's signature.

        The first function that matches is condidered a 'candidate'. If a new candidate is found that is more specific
        (in the sence that one or more of the arguments are subclasses of those of the candidate),
        the candidate is replaced. The final remaining candidate is called, and the match is cached in the functions dict.

        Args:
            *args: Positional arguments for the function.
            **kwargs: Keyword arguments for the function.

        Returns:
            return value from the called function

        Raises:
            NotImplementedError: If no function is found for the given signature.
        """
        candidate = None
        binding = self.signature.bind(*args, **kwargs)  # throws if arguments don't match the signature
        for sig_key, func in self.functions.items():
            if all(isinstance(v, t) for v, t in zip(binding.arguments.values(), sig_key)):
                # found a match
                if candidate is None or all(issubclass(t, s) for t, s in zip(sig_key, candidate[0])):
                    # the match is more specific than we had until now, replace the candidate
                    candidate = (sig_key, func)

        if candidate is None:
            print(self.list_signatures())
            raise NotImplementedError(
                f"No function {self.name} found for signature {[type(arg) for arg in args]}, /, *, {[name + ':' + str (type(value)) for name, value in kwargs.items()]}"
            )

        # also register the function with this specific argument types, so that we don't need to look it up again
        self.functions[candidate[0]] = candidate[1]
        return candidate[1]


def dispatch(func: Callable) -> Dispatcher:
    """Decorator to register a function with the dispatcher.

    The decorated function can be called normally, and the dispatcher
    will take care of calling the correct function under the hood.
    """
    try:
        dispatcher = _dispatchers[func.__name__]
    except KeyError:
        dispatcher = Dispatcher(func.__name__)
    dispatcher.register(func)
    return dispatcher


_dispatchers = {}


def _line(f: Callable) -> str:
    return f"{f.__code__.co_filename}:{f.__code__.co_firstlineno}"
