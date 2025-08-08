from enum import IntEnum

"""
Enum representing indices in row of IMU data
"""
class ImuIndex(IntEnum):
    AX = 0
    AY = 1
    AZ = 2
    WX = 3
    WY = 4
    WZ = 5
    
class GyrParams(IntEnum):
    SX = 0
    SY = 1
    SZ = 2
    NO_X = 3
    NO_Y = 4
    NO_Z = 5
    BX = 6
    BY = 7
    BZ = 8
    EX = 9
    EY = 10
    EZ = 11
    
class AccParams(IntEnum):
    SX = 0
    SY = 1
    SZ = 2
    NO_X = 3
    NO_Y = 4
    NO_Z = 5
    BX = 6
    BY = 7
    BZ = 8