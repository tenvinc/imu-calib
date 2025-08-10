import numpy as np
import scipy.optimize as optimize

from code.imu_model import sensor_error_model, misalignment
from code.datatypes import Quaternion, MotionSegment, ImuSegmentMap
from code.calib_params import CalibParams

def find_calib_params_acc(least_squares, residual, theta, accelerations, idxs_standstill, calib_params: CalibParams):
    '''
    Find calibration parameters according to cost function from eq. (10)
    For details see residual_acc function inside cost_functions.py
    '''
    res = optimize.least_squares(residual, theta, 
                                 args=(accelerations,
                                       idxs_standstill,
                                       calib_params.gravity_norm,
                                       least_squares,),
                                 max_nfev = calib_params.acc_max_nfev,
                                 x_scale = calib_params.acc_x_scales, 
                                 method='trf', loss='soft_l1',
                                 bounds = [
                                     calib_params.acc_param_bounds_min,
                                     calib_params.acc_param_bounds_max
                                 ]
        )
    return res.x

def find_calib_params_gyr(least_squares, residual, theta, ang_velocities, accelerations, good_motion_segments, segment_map, dt, calib_params: CalibParams):
    '''
    Find calibration parameters according to cost function from eq. (16)
    For details see residual_gyr function inside cost_functions.py
    '''
    res = optimize.least_squares(
            residual, 
            theta, 
            args=(ang_velocities, 
                  accelerations,
                  good_motion_segments,
                  segment_map,
                  dt,
                  least_squares,),
            max_nfev = calib_params.gyr_max_nfev,
            x_scale = calib_params.gyr_x_scales, 
            method='trf', loss='soft_l1',
            bounds = [
                calib_params.gyr_param_bounds_min,
                calib_params.gyr_param_bounds_max
            ]
        )
    return res.x

def calibrate_accelerometer(measurements, sensor_errors):
    '''
    Calibrate sensor measurements according to the model.
    See eq. (7).
    '''
    M, b = sensor_error_model(sensor_errors[0:9])
    C = np.linalg.inv(M)

    calibrated_measurements = np.copy(measurements)
    for measurement in calibrated_measurements:
        measurement[:] = C @ (measurement - b)

    return calibrated_measurements

def calibrate_gyroscope(measurements, sensor_errors, epsilon):
    '''
    Calibrate sensor measurements according to the model.
    See eq. (8).
    '''
    M, b = sensor_error_model(sensor_errors[0:9])
    C = np.linalg.inv(M)
    Rm = np.linalg.inv(misalignment(epsilon))

    calibrated_measurements = np.copy(measurements)
    for measurement in calibrated_measurements:
        measurement[:] = C @ Rm @ measurement - C @ b

    return calibrated_measurements

def integrate_gyroscope(roll, pitch, yaw, measurements, dt, return_as = 'array'):
    q = Quaternion.from_euler(roll, pitch, yaw)
    orientations = []
    for w in measurements:
        q = q.prod(Quaternion.exactFromOmega((w) * dt))
        if return_as == 'array':
            orientations.append(q.q)
        else:
            orientations.append(q)
    return orientations

def filter_good_motion_segments(segment_map: ImuSegmentMap, motion_segments: list[MotionSegment], calib_params: CalibParams) -> list[MotionSegment]:
    filtered = []
    for segment in motion_segments:
        if not is_motion_segment_duration_good(segment, calib_params) or \
            not is_standstill_before_after_valid(segment_map, segment, calib_params):
            continue
        filtered.append(segment)
    return filtered

def is_motion_segment_duration_good(segment: MotionSegment, calib_params: CalibParams):
    segment_len = segment.size
    return segment_len >= calib_params.motion_segment_min_len and segment_len <=calib_params.motion_segment_max_len

def is_standstill_before_after_valid(segment_map: ImuSegmentMap, segment: MotionSegment, calib_params: CalibParams):
    prev_ss, next_ss = segment_map.query_next_prev_ss(segment)
    if prev_ss is None or next_ss is None:
        return False
    return prev_ss.size > calib_params.motion_standstill_req_len and \
        next_ss.size > calib_params.motion_standstill_req_len