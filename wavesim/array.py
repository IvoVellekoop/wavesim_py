from numbers import Number

import numpy as np
from typing import Union, Sequence, Optional, SupportsIndex, Callable, get_type_hints
from abc import ABC, abstractmethod


# Define type aliases for better readability
scalar = Number
array_like = Union[np.ndarray, scalar]
shape_type = Sequence[int]


class _Dispatcher:
    """
    Helpere class to define a series of multiple dispatch functions (``_mix``, ``_multiply``, etc)
    on the Array object.

    Attributes:
        functions (dict): A dictionary to store functions with their type signatures.
        symmetry (tuple): A tuple to store symmetrical permutations of arguments
    """

    def __init__(self, symmetry=()):
        """
        Initialize the Dispatcher with optional symmetry.

        Args:
            symmetry (tuple): Optional symmetrical permutations of arguments.
                When present, this indicates that the function will have the same results when the arguments are swapped.
                This argument holds a tuple of tuples that represent permutations of the arguments.
                These permutations give the 0-based indices of the arguments, in their new order.
                For example, ((1,0)) indicates that f(a,b) = f(b,a), and
                ((2,3,0,1,4)) indicates that f(alpha,a,b,beta,out) = f(alpha,beta,a,b,out).
        """
        self.functions = {}
        self.symmetry = symmetry

    def register(self, func: Callable):
        """
        Register a function with the dispatcher.

        Args:
            func (Callable): The function to register.

        Raises:
            ValueError: If a function with the same signature is already registered.
        """
        type_hints = get_type_hints(func)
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


def dispatch(func: Callable):
    """Decorator to register a function with the dispatcher.

    The decorated function can be called normally, and the dispatcher
    will take care of calling the correct function under the hood.
    """
    dispatcher = getattr(Array, func.__name__)
    dispatcher.register(func)
    return dispatcher


class Array(ABC):
    """Array interface, common for all backends

    A backend should register the following functions using the @dispatch decorator:
    - _mix(alpha: scalar, a: Array, beta: scalar, b: Array, out: Array)
    - _multiply(a: Array, b: Array, out: Array)
    - _divide(a: Array, b: Array, out: Array)
    - _matmul(matrix: Array, x: Array, axis: int, out: Array)
    - _scale(alpha: scalar, a: Array, offset: scalar, out: Array)
    - _inner_product(a: Array, b: Array) -> complex
    - _set(a: Array, value: array_like)
    - _set(a: Array, value: scalar)

    Where one or more of the Array classes is replaced by the specific backend class.
    """

    # Declare dispatchers for the different functions
    # Some functions have a symmetry that allows them to be called with the arguments swapped
    # For these functions, we specify a list of permuted arguments that should be tried as well.
    _mix = _Dispatcher(symmetry=((2, 3, 0, 1, 4),))  # (alpha: scalar, a: Array, beta: scalar, b: Array, out: Array):
    _multiply = _Dispatcher(symmetry=((1, 0, 2),))  # (a: Array, b: Array, out: Array):
    _divide = _Dispatcher()  # def _divide(a: Array, b: Array, out: Array):
    _matmul = _Dispatcher()  # (matrix: Array, x: Array, axis: int, out: Array):
    _scale = _Dispatcher()  # (alpha: scalar, a: Array, offset: scalar, out: Array):
    _inner_product = _Dispatcher(symmetry=((1, 0),))  # (a: NumpyArray, b: NumpyArray) -> complex:
    _set = _Dispatcher()

    def __init__(self, /, *, pos: Optional[shape_type], shape: shape_type, dtype: np.dtype):
        if pos is None:
            pos = (0,) * len(shape)
        elif len(pos) != len(shape):
            raise ValueError("Position and shape must have the same number of dimensions")
        self.pos = tuple(pos)
        self.shape = tuple(shape)
        self.slices = box(start=pos, stop=np.add(pos, shape))
        self.dtype = dtype
        self.end_pos = np.add(self.pos, self.shape)  # this is used a lot so we cache it

    def __getitem__(self, slices: Union[slice, Sequence[Union[slice, SupportsIndex]]]) -> Optional["Array"]:
        """Return a view of the array with the specified slices.

        Returns a partial view if the slices are partially outside of the object.
        Returns None if the slices are completely located outside of the object.
        Args:
            slices: tuple of slices for each dimension. These slices are in *absolute* positions. For example, a value of 0 will lie outside of the array if it has a pos > 0.
                negative numbers are counted from the end of the array, which is located at pos+shape.
                starting points of None are treated as 0, and end points of None are treated as pos+shape.
                If part of the slice is out of bounds of the array, the slice is adjusted so that it fits. This means that the size of the returned array
                need not match the slice length and may even be zero.
        """
        # Check if slices are out of bounds. When completely out of bounds, return None
        # when partially out of bounds, adjust the bounds so that the slice fits
        if not isinstance(slices, tuple):
            slices = (slices,)
        new_slices = []
        for d, s in enumerate(slices):
            if isinstance(s, slice):
                start, stop, step = s.indices(self.pos[d] + self.shape[d])  # interpret slice
                if step is not None and step != 1:
                    raise NotImplementedError("Slices with step != 1 are not supported")
            else:
                assert isinstance(s, SupportsIndex)
                start = s
                stop = s + 1

            # convert to relative position
            start = max(0, start - self.pos[d])
            stop = min(self.shape[d], stop - self.pos[d])
            if start > stop:
                return None  # completely out of bounds
            new_slices.append(slice(start, stop, 1))

        # add : slices for the remaining dimensions
        new_slices.extend(self.slices[len(new_slices) :])
        retval = self._slice(tuple(new_slices))
        if retval is None or retval.size == 0:
            return None
        return retval

    def __setitem__(self, slices: Sequence[Union[slice, SupportsIndex]], value: Union["Array", array_like]):
        """Set the data of the array with the specified slices.

        The value can be a scalar, a numpy array, or another Array object.
        """
        s = self[slices]
        s.set(value)

    def set(self, value):
        """Copy data into this array

        The data source may have any type that is supported by the specific array backend (see _set).
        Implementations should at least supports values of type np.ndarray.
        Array types are automatically converted to np.ndarray data through gather if no optimized version _set is available.
        """
        _set(self, value)

    @property
    def ndim(self):
        """Number of dimensions"""
        return len(self.shape)

    @property
    def size(self):
        """Total number of elements"""
        return np.prod(self.shape)

    @abstractmethod
    def _slice(self, slices: tuple[slice, ...]) -> "Array":
        """Returns a slice of the array.

        This function is called by __getitem__ to create a view of the array.
        Positions are *relative* to the start of the array (relative to self.pos)
        The slices are all guaranteed lie inside the array boundaries
        """
        ...

    @abstractmethod
    def gather(self):
        """Return the data as a numpy array"""
        ...

    def enclosing_circle(self) -> tuple[complex, float]:
        """Computes a circle enclosing all complex values in the array

        The circle does not need to be the smallest enclosing circle. It just should be large enough to contain all values:

        max |x-c| ≤ r

        Returns:
            (c:complex, r:float) the center and radius of the circle
        """
        raise NotImplementedError(f"allocate not implemented for {self}")

    def fft(self, axes: Optional[Sequence[int]] = None):
        """Perform an in-place FFT along the specified axis"""
        raise NotImplementedError(f"fft not implemented for {self}")

    def ifft(self, axes: Optional[Sequence[int]] = None):
        """Perform an in-place inverse FFT along the specified axis"""
        raise NotImplementedError(f"ifft not implemented for {self}")

    def factory(self) -> "Factory":
        """Returns a factory object that can be used to create new arrays with properties equal to the current array."""
        return Factory(self.__class__, pos=self.pos, shape=self.shape, dtype=self.dtype)

    def copy(self) -> "Array":
        """Return a copy of the array
        Note: todo: this default implementaton is inefficient and should be optimized by subclasses.
        """
        return self.factory().new(data=self.gather())


class Factory:
    def __init__(self, constructor: callable, **kwargs):
        self.constructor = constructor
        self.arguments = kwargs

    def new(self, data: Optional[array_like] = None, **kwargs):
        """Return an empty array with the same shape, position, and data type as this array, unless overridden."""
        kwargs = {**self.arguments, **kwargs}  # use defaults for missing arguments
        if data is not None and not np.isscalar(data):
            kwargs["shape"] = data.shape
            if len(kwargs["pos"]) != data.ndim:
                kwargs["pos"] = (0,) * data.ndim
        return self.constructor(data, **kwargs)


@dispatch
def _set(a: Array, value: Array):
    """Copies data from one array to the other, using a numpy array as intermediate."""
    assert a.shape == value.shape
    assert a.pos == value.pos
    _set(a, value.gather())


def box(*, start: shape_type, stop: shape_type) -> tuple[slice, ...]:
    """Create a tuple of slices that selects a block of an array.

    Args:
        start: The start position of the block.
        stop: The end position of the block.
    """
    return tuple(slice(f, l) for f, l in zip(start, stop))
