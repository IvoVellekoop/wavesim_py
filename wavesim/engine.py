from abc import ABC, abstractmethod

class Array(ABC):
    """Array interface, common for all backends

    """

    pos: tuple[int, ...]
    shape: tuple[int, ...]

    @abstractmethod
    def gather(self):
        """Return the data as a numpy array"""
        ...

    @property
    def dense(self):
        """Return True if the array is dense"""
        return not self.sparse

    @abstractmethod
    def split(self, axis: int, pos: int) -> tuple[Optional["Array"], Optional["Array"]]:
        """Split the array along the specified axis

        This function returns (writable) views of the data. The original data is not copied.

        Args:
            axis: axis along which to split
            pos: position at which to split. This is the absolute position (not relative to self.pos)
        Returns:
            tuple of the part before the split and the part after the split. If one of the parts is empty, it is None.
        """
        ...
