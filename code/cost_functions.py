import numpy as np

from code.imu_model import sensor_error_model, misalignment
from code.datatypes import Quaternion, ImuSegmentMap

def residual_acc(theta, accs, idxs, gravity_norm, least_squares = True):
    '''
    Accelerometer cost function according to equation (10) in the paper
    '''
    M, b = sensor_error_model(theta[0:9])
    C = np.linalg.inv(M)
    
    z = np.zeros(3 * np.sum(idxs))
    standstill_counter = 0;
    for i, standstill in enumerate(idxs):
        if standstill:
            acc = C @ (accs[i].T - b)
            # equations (11) and (12)
            roll = np.arctan2(acc[1], acc[2])
            pitch = np.arctan2(-acc[0], np.sqrt(acc[2]**2 + acc[1]**2))

            # equation (13)
            u = gravity_norm * np.array([-np.sin(pitch),
                                    np.cos(pitch)*np.sin(roll),
                                    np.cos(pitch)*np.cos(roll)])
            residual = u - acc

            z[3*standstill_counter]     = residual[0]
            z[3*standstill_counter + 1] = residual[1]
            z[3*standstill_counter + 2] = residual[2]
            standstill_counter += 1
           
    if least_squares:
        return z.flatten()
    else:
        return z.flatten() @ z.flatten()


def residual_gyr(theta, gyrs, accs, segment_map: ImuSegmentMap, dt, least_squares = True):
    '''
    Gyroscope cost function according to equation (16) in the paper
    '''
    M, b = sensor_error_model(theta[0:9])
    C = np.linalg.inv(M)
    
    acc_to_gyro = misalignment(theta[-3:])
    Rm = np.linalg.inv(acc_to_gyro)
    
    # find the indexes, when the sensor was rotated
    motion_segments = segment_map.motion_segments
    margin = 5
    
    z = np.zeros(2 * len(motion_segments))
    for i, motion_segment in enumerate(motion_segments):
        prev_ss, next_ss = segment_map.query_next_prev_ss(motion_segment) 

        if prev_ss is None or next_ss is None:
            continue
        
        adj_prev_ss_start = prev_ss.start if prev_ss.start == 0 else prev_ss.start + margin
        adj_prev_ss_end = prev_ss.end if prev_ss.end == segment_map.data_length else prev_ss.end - margin
        acc_start = np.mean(accs[adj_prev_ss_start:adj_prev_ss_end,:], axis=0)
        
        roll_start_acc = np.arctan2(acc_start[1], acc_start[2])
        pitch_start_acc = np.arctan2(-acc_start[0], np.sqrt(acc_start[2]**2 + acc_start[1]**2))
        yaw_start = 0.0
        
        # gyroscope measurements during rotation, w_j in eq. (16)
        adj_motion_start = motion_segment.start - margin
        adj_motion_end = motion_segment.end + margin
        gyr = gyrs[adj_motion_start:adj_motion_end,:]
        # equivalent to R_{a, j_start} in eq. (16)
        q = Quaternion.from_euler(roll_start_acc, pitch_start_acc, yaw_start)
        for w in gyr:
            w_b = C @ Rm @ w - C @ b
            q_upd = Quaternion.exactFromOmega((w_b) * dt)
            q = q.prod(q_upd)

        roll_end_gyr, pitch_end_gyr,_ = q.to_euler()
        
        adj_next_ss_start = next_ss.start if next_ss.start == 0 else next_ss.start + margin
        adj_next_ss_end = -1 if next_ss.end == segment_map.data_length else next_ss.end - margin
        acc_end = np.mean(accs[adj_next_ss_start:adj_next_ss_end], axis=0)
        roll_end_acc = np.arctan2(acc_end[1], acc_end[2])
        pitch_end_acc = np.arctan2(-acc_end[0], np.sqrt(acc_end[2]**2 + acc_end[1]**2))
        
        ori_diff_gyr = np.array([[roll_end_gyr,
                                 pitch_end_gyr]])
        ori_diff_acc = np.array([[roll_end_acc,
                                 pitch_end_acc]])

        # equivalent to (Rg{w} * R_{a, j_start})^T in eq. (16)
        qgyr = Quaternion.from_euler(roll_end_gyr, pitch_end_gyr, 0.0)
        # R_{a, j_end} in eq. (16)
        qacc = Quaternion.from_euler(roll_end_acc, pitch_end_acc, 0.0)

        qdiff = qacc.prod(qgyr.conj())
        euldiff = qdiff.to_euler()
        
        z[2*i]     = euldiff[0]
        z[2*i + 1] = euldiff[1]
           
    if least_squares:
        return z.flatten()
    else:
        return z.flatten() @ z.flatten()
