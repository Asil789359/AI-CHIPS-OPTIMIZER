"""
Hardware abstraction layer for chip architectures.
"""

from .hardware import HardwareRegistry, HardwareTarget, Precision

__all__ = ['HardwareRegistry', 'HardwareTarget', 'Precision']
