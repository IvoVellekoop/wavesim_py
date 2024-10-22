from typing import Callable, get_type_hints


class Dispatcher:
    """
    Helpere class to define a series of multiple dispatch functions (``_mix``, ``_multiply``, etc)
    on the Array object.

    Attributes:
        functions (dict): A dictionary to store functions with their type signatures.
        symmetry (tuple): A tuple to store symmetrical permutations of arguments
    """

    _dispatchers = {}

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
                ((2,3,0,1,4)) indicates that f(alpha,a,b,beta,out) = f(alpha,beta,a,b,out).
        """
        self.functions = {}
        self.symmetry = symmetry
        if function_name in Dispatcher._dispatchers:
            raise KeyError(f"A dispatcher for  '{function_name}' already exists.")
        Dispatcher._dispatchers[function_name] = self

    def register(self, func: Callable):
        """
        Register a function with the dispatcher.

        Args:
            func (Callable): The function to register.

        Raises:
            ValueError: If a function with the same signature is already registered.
        """
        type_hints = get_type_hints(func)
        type_hints.pop("return", None)  # remove the return type if present
        signature = tuple(type_hints.values())
        if signature in self.functions and self.functions[signature] is not func:
            def1 = self.functions[signature].__code__
            def2 = func.__code__
            raise ValueError(
                f"""
                Function with signature {signature} already registered.
                First definition {def1.co_filename}:{def1.co_firstlineno}
                Second definition {def2.co_filename}:{def2.co_firstlineno}."""
            )
        self.functions[signature] = func

        # also register the versions with the arguments swapped
        # only register if not already present (which is the case if the signature is symmetric)
        for perm in self.symmetry:
            s = tuple(signature[p] for p in perm)
            if s not in self.functions:
                self.functions[s] = func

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
        signature = [type(arg) for arg in args]
        try:
            func = self.functions[tuple(signature)]
            return func(*args, **kwargs)
        except KeyError:
            return self.lookup(signature)(*args, **kwargs)

    def lookup(self, signature: list) -> Callable:
        """
        Lookup the most specific function for the given signature.

        This function scans all registered functions to see if they match the signature in the sense
        that all arguments of the signature are ``issubclass`` of the arguments of the registered function's signature.

        The first function that matches is condidered a 'candidate'. If a new candidate is found that is more specific
        (in the sence that one or more of the arguments are subclasses of those of the candidate),
        the candidate is replaced. The final remaining candidate is returned

        Args:
            signature (list): The type signature of the arguments.

        Returns:
            Callable: The most specific function for the given signature.

        Raises:
            NotImplementedError: If no function is found for the given signature.
        """
        candidate = None
        for sig, func in self.functions.items():
            if not all(issubclass(t, s) for t, s in zip(signature, sig)):
                continue
            if candidate is None or all(issubclass(t, s) for t, s in zip(sig, candidate[0])):
                # found a more specific match, replace the candidate
                candidate = (sig, func)

        if candidate is None:
            raise NotImplementedError(f"No function found for signature {signature}")

        self.register(candidate[1])
        return candidate[1]


def dispatch(func: Callable) -> Dispatcher:
    """Decorator to register a function with the dispatcher.

    The decorated function can be called normally, and the dispatcher
    will take care of calling the correct function under the hood.
    """
    try:
        dispatcher = Dispatcher._dispatchers[func.__name__]
    except KeyError:
        dispatcher = Dispatcher(func.__name__)
    dispatcher.register(func)
    return dispatcher
