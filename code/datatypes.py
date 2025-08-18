import numpy as np
from enum import IntEnum

from code.imu_model import skew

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
    
"""
Enum representing indices in gyroscope param vector
"""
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
    
"""
Enum representing indices in accelerometer param vector
"""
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

class Quaternion():
    '''
    Quaternion class. Supports multiplication, normalization, conversion to matrix form.
            Notation: right-handed, passive, local-to-global.
    '''
    def __init__(self, q = [1, 0, 0, 0]):
        self._q = np.array(q).reshape((4,1))
        
    @property
    def q(self):
        return self._q
    
    @q.setter
    def q(self, value):
        self._q = value
    
    @property
    def r(self):
        return self._q[0,0]
    
    @property
    def w(self):
        return self._q[0,0]
    
    @property
    def x(self):
        return self._q[1,0]
    
    @property
    def y(self):
        return self._q[2,0]
    
    @property
    def z(self):
        return self._q[3,0]

    @property
    def v(self):
        return self._q[1:,0]

    @classmethod
    def fromRV(cls, r, v):
        return Quaternion([r, v[0], v[1], v[2]])
    
    @classmethod
    def exactFromOmega(cls, w):
        wnorm = np.linalg.norm(w)
        if (wnorm > 0.00001):
            return Quaternion.fromRV(np.cos(wnorm*0.5), (w / wnorm * np.sin(wnorm*0.5)).flatten())
        else:
            return Quaternion.identity()

    @classmethod
    def from_euler(cls, roll, pitch, yaw):
        halfRoll = roll / 2.0
        halfPitch = pitch / 2.0
        halfYaw = yaw / 2.0
        w = np.cos(halfRoll) * np.cos(halfPitch) * np.cos(halfYaw) + np.sin(halfRoll) * np.sin(halfPitch) * np.sin(halfYaw)
        x = np.sin(halfRoll) * np.cos(halfPitch) * np.cos(halfYaw) - np.cos(halfRoll) * np.sin(halfPitch) * np.sin(halfYaw)
        y = np.cos(halfRoll) * np.sin(halfPitch) * np.cos(halfYaw) + np.sin(halfRoll) * np.cos(halfPitch) * np.sin(halfYaw)
        z = np.cos(halfRoll) * np.cos(halfPitch) * np.sin(halfYaw) - np.sin(halfRoll) * np.sin(halfPitch) * np.cos(halfYaw)
        return Quaternion([w, x, y, z])
    
    @classmethod
    def identity(cls):
        return Quaternion([1, 0, 0, 0])

    def norm(self):
        return np.linalg.norm(self._q)
    
    def conj(self):
        return Quaternion.fromRV(self.r, -1 * self.v)

    def prod(self, other):
        return Quaternion.fromRV(self.r * other.r - self.v.dot(other.v),
                                 self.r * other.v + other.r * self.v + np.cross(self.v, other.v))
    
    def Rm(self):
        return (self.w**2 - self.v.T @ self.v) * np.eye(3)\
                + 2 * np.outer(self.v, self.v.T) + 2 * self.w * skew(self.v)
    
    def normalize(self):
        norm = np.sqrt(self.w**2 + self.x**2 + self.y**2 + self.z**2)
        self.q[0,0] /= norm
        self.q[1,0] /= norm
        self.q[2,0] /= norm
        self.q[3,0] /= norm

    def normalized(self):
        norm = np.sqrt(self.w**2 + self.x**2 + self.y**2 + self.z**2)
        return Quaternion(self.q / norm)

    def to_euler(self):
        q = self.q
        t0 = 2.0 * (q[0] * q[1] + q[2] * q[3])
        t1 = 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2])
        roll = np.arctan2(t0, t1)[0]
        t2 = 2.0 * (q[0] * q[2] - q[3] * q[1])
        t2 = 1.0 if t2 > 1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch = np.arcsin(t2)[0]
        t3 = 2.0 * (q[0] * q[3] + q[1] * q[2])
        t4 = 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3])
        yaw = np.arctan2(t3, t4)[0]
        return (roll, pitch, yaw)

class MotionSegment():
    '''
    Represents a segment of motion, defined by start and end index (not inclusive)
    '''
    def __init__(self, start: int, end: int, id: int):
        self.id = id
        self.start = start
        # Not inclusive
        self.end = end
    
    @property
    def size(self):
        return self.end - self.start
    
    def __str__(self):
        return f"RotatingSegment(start={self.start}, end={self.end})"
    
    def __repr__(self):
        return self.__str__()

class StandstillSegment():
    '''
    Represents a segment of standstill, defined by start and end index (not inclusive)
    '''
    def __init__(self, start: int, end: int, id: int):
        self.id = id
        self.start = start
        # Not inclusive
        self.end = end

    @property
    def size(self):
        return self.end - self.start
    
    def __str__(self):
        return f"StandstillSegment(start={self.start}, end={self.end})"
    
    def __repr__(self):
        return self.__str__()
    
class ImuSegmentMap():
    '''
    Represents segmentation of IMU data into standstill and rotating segments.
    '''
    def __init__(self, standstill_flags):
        self._standstill_segments = []
        self._motion_segments = []
        # Mapping each motion_segment to previous and next standstill segment
        self._motion_adj_ss_map = {}
        self._data_len = standstill_flags.shape[0]

        standstill_changes = np.hstack((0, np.diff(standstill_flags)))
        motion_changes = np.where(standstill_changes != 0)[0]

        # Segment into standstill and motion segments
        running_idx = 0
        for idx in motion_changes:
            if standstill_changes[idx] > 0: 
                motion_segment = MotionSegment(running_idx, idx, len(self._motion_segments))
                running_idx = motion_segment.end
                self._motion_segments.append(motion_segment)
                self._motion_adj_ss_map[motion_segment.id] = (len(self._standstill_segments) - 1, len(self._standstill_segments))
            if standstill_changes[idx] < 0: 
                standstill_segment = StandstillSegment(running_idx, idx, len(self._standstill_segments))
                running_idx = standstill_segment.end
                self._standstill_segments.append(standstill_segment)
                
        if standstill_flags[-1] == 1:
            standstill_segment = StandstillSegment(running_idx, standstill_flags.shape[0], len(self._standstill_segments))
            self._standstill_segments.append(standstill_segment)
        else:
            motion_segment = MotionSegment(running_idx, standstill_flags.shape[0], len(self._motion_segments))
            self._motion_segments.append(motion_segment)
            self._motion_adj_ss_map[motion_segment.id] = (len(self._standstill_segments) - 1, None)

    @property
    def motion_segments(self):
        return self._motion_segments

    @property
    def standstill_segments(self):
        return self._standstill_segments
    
    @property
    def data_length(self):
        return self._data_len
    
    def query_next_prev_ss(self, motion_segment):
        prev_ss_idx, next_ss_idx = self._motion_adj_ss_map[motion_segment.id]
        prev_ss = None if prev_ss_idx is None or prev_ss_idx < 0 or prev_ss_idx >= len(self._standstill_segments) else self._standstill_segments[prev_ss_idx]
        next_ss = None if next_ss_idx is None or next_ss_idx < 0 or next_ss_idx >= len(self._standstill_segments) else self._standstill_segments[next_ss_idx]
        return (prev_ss, next_ss)