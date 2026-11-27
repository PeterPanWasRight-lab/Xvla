"""Protocol layer (verbatim copies from lerobot robots/hs_robot — do not edit).

- ``hrcs3``:     TCP 25000 command protocol, Teach_Move session, IO, force read.
- ``hrcs3_udp``: UDP 26000 Dist channel — InPos realtime stream + pose/force feedback.
"""

from .hrcs3 import Hrcs3CommandClient, Hrcs3IoController, Hrcs3ProtocolError, Hrcs3TeachMoveController
from .hrcs3_udp import Hrcs3DistUdpClient

__all__ = [
    "Hrcs3CommandClient",
    "Hrcs3IoController",
    "Hrcs3ProtocolError",
    "Hrcs3TeachMoveController",
    "Hrcs3DistUdpClient",
]
