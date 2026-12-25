function [trajectories, anchors] = env_setup_D( ...
        Vehicle_num, Anchor_num, N_steps, dt_imu, t_end, ...
        trajectory_type, trajectory_velocity, env_range)
% =========================================================================
% 函数名称: env_setup_D.m
% 功能描述: 高度固定为 8m、水平场地由 env_range 控制的基站与三类轨迹生成函数
%   env_range           : 水平场地边长 (默认 80)，仅缩放基站与场地范围，轨迹幅度锁定在 80m 基准不变
%   trajectory_type = 1 : 自南向北匀速直线 (共垂直平面，俯视图平行展开，高度交错)
%   trajectory_type = 2 : 圆角矩形轨迹 (3秒恒速90°圆弧转角，俯视图各车矩形不重叠，定高不同层)
%   trajectory_type = 3 : III级蜂窝型轨迹 (轨迹尺寸固定以 80m 场地为基准)
% =========================================================================

    if nargin < 6 || isempty(trajectory_type)
        trajectory_type = 3;
    end
    if nargin < 7 || isempty(trajectory_velocity)
        trajectory_velocity = 3;
    end
    if nargin < 8 || isempty(env_range)
        env_range = 80;
    end

    % --- 1. 定义候选基站坐标池 (15x3) ---
    % 场地与基站水平坐标随 env_range 等比放缩；垂直高度固定按 8m 缩放；轨迹幅度锁定在 80m 基准不变
    anchor_scale_xy = env_range / 120;
    traj_scale_xy   = 80 / 120;
    scale_z         = 8 / 15;
    center_xy       = env_range / 2;

    raw_anchors_pool = [
          0,   0, 1.0;  % 1: 左下角
        120, 120, 1.0;  % 2: 右上角
          0, 120, 1.0;  % 3: 左上角
        120,   0, 1.0;  % 4: 右下角
         60,  60, 1.0;  % 5: 中心点
         60,   0, 1.0;  % 6: 下边界中点
          0,  60, 1.0;  % 7: 左边界中点
        120,  60, 2.0;  % 8: 右边界中点
         60, 120, 1.0;  % 9: 上边界中点
         30,  90, 2.0;  % 10: 左上内部偏移点
         90,  30, 1.5;  % 11: 右下内部偏移点
         30,  30, 1.5;  % 12: 左下内部偏移点
         90,  90, 1.5;  % 13: 右上内部偏移点
         20,  60, 1.5;  % 14: 左中内部偏移点
        100,  60, 1.5   % 15: 右中内部偏移点
    ];

    all_anchors_pool = [raw_anchors_pool(:, 1:2) * anchor_scale_xy, ...
                        raw_anchors_pool(:, 3)   * scale_z];

    if Anchor_num > size(all_anchors_pool, 1) || Anchor_num < 1
        error('Anchor_num must be in the range 1-%d.', ...
            size(all_anchors_pool, 1));
    end
    anchors = all_anchors_pool(1:Anchor_num, :);

    if Vehicle_num > 18 || Vehicle_num < 1
        error('Vehicle_num must be in the range 1-18.');
    end

    % --- 2. 根据 trajectory_type 解析生成各车辆的三维真实运动轨迹 (固定 80m 基准幅度，围绕 center_xy 居中) ---
    v_rate       = trajectory_velocity;
    trajectories = struct();
    time_vec     = (0:N_steps-1)' * dt_imu;

    switch trajectory_type
        % =================================================================
        % 类型 1: 所有车辆从南端同一垂直平面出发，统一朝北(+Y)走直线
        %         轨迹跨度锁定在 80m 基准 (横向跨度 52m，纵向前进 v_rate*t_end)，自动居中于 center_xy
        % =================================================================
        case 1
            v_north  = v_rate;
            Y0_plane = center_xy - 0.5 * v_north * t_end; % 保证轨迹沿 Y 轴对称居中于 center_xy (env_range=80,t=20,v=3时为10m)

            if Vehicle_num == 1
                x_list = center_xy;
            else
                x_list = center_xy + linspace(-26.0, 26.0, Vehicle_num);
            end

            z_layers = [1.5, 4.0, 6.5];

            for n = 1:Vehicle_num
                X0_n = x_list(n);
                Zc_n = z_layers(mod(n - 1, 3) + 1) + 0.35 * (-1)^n;

                X_vec  = X0_n * ones(N_steps, 1);
                Y_vec  = Y0_plane + v_north * time_vec;
                Z_vec  = Zc_n * ones(N_steps, 1);

                Vx_vec = zeros(N_steps, 1);
                Vy_vec = v_north * ones(N_steps, 1);
                Vz_vec = zeros(N_steps, 1);

                Ax_vec = zeros(N_steps, 1);
                Ay_vec = zeros(N_steps, 1);
                Az_vec = zeros(N_steps, 1);

                Theta_true = (pi / 2) * ones(N_steps, 1);

                P_true = [X_vec, Y_vec, Z_vec];
                V_true = [Vx_vec, Vy_vec, Vz_vec];
                A_true = [Ax_vec, Ay_vec, Az_vec];

                trajectories = store_vehicle_state( ...
                    trajectories, n, time_vec, P_true, V_true, A_true, Theta_true);
            end

        % =================================================================
        % 类型 2: 圆角矩形轨迹 (3秒恒速90°圆弧转弯)
        %         轨迹尺寸锁定在 80m 基准不变，矩形中心围绕 (center_xy, center_xy) 分布
        % =================================================================
        case 2
            T_turn = 3.0;
            w_turn = (pi / 2) / T_turn;
            z_list = linspace(1.2, 6.8, Vehicle_num);

            T_leg_base = max(1.5, (t_end - 4 * T_turn) / 4);

            for n = 1:Vehicle_num
                v_n   = (0.85 + 0.14 * n) * v_rate;
                Tx_n  = T_leg_base * (1.05 + 0.04 * mod(n, 3));
                Ty_n  = T_leg_base * (0.95 + 0.04 * mod(n + 1, 3));

                shift_angle = 2 * pi * (n - 1) / Vehicle_num;
                cx_n = center_xy + 3.5 * cos(shift_angle);
                cy_n = center_xy + 3.5 * sin(shift_angle);

                R_arc  = v_n / w_turn;
                Lx     = v_n * Tx_n;
                Ly     = v_n * Ty_n;
                H_rect = Ly + 2 * R_arc;

                seg_durations = [Tx_n, T_turn, Ty_n, T_turn, Tx_n, T_turn, Ty_n, T_turn];
                seg_cum       = [0, cumsum(seg_durations)];
                T_cycle       = seg_cum(end);

                Theta_true = zeros(N_steps, 1);
                Vx_vec     = zeros(N_steps, 1);
                Vy_vec     = zeros(N_steps, 1);
                Vz_vec     = zeros(N_steps, 1);
                Ax_vec     = zeros(N_steps, 1);
                Ay_vec     = zeros(N_steps, 1);
                Az_vec     = zeros(N_steps, 1);

                phase_rot = mod(n - 1, 4) * (pi / 2);

                for k = 1:N_steps
                    t_mod      = mod(time_vec(k), T_cycle);
                    num_cycles = floor(time_vec(k) / T_cycle);
                    psi_base   = num_cycles * 2 * pi;

                    if t_mod <= seg_cum(2)
                        psi_k = psi_base + 0;
                        wk    = 0;
                    elseif t_mod <= seg_cum(3)
                        dt_s  = t_mod - seg_cum(2);
                        psi_k = psi_base + w_turn * dt_s;
                        wk    = w_turn;
                    elseif t_mod <= seg_cum(4)
                        psi_k = psi_base + pi/2;
                        wk    = 0;
                    elseif t_mod <= seg_cum(5)
                        dt_s  = t_mod - seg_cum(4);
                        psi_k = psi_base + pi/2 + w_turn * dt_s;
                        wk    = w_turn;
                    elseif t_mod <= seg_cum(6)
                        psi_k = psi_base + pi;
                        wk    = 0;
                    elseif t_mod <= seg_cum(7)
                        dt_s  = t_mod - seg_cum(6);
                        psi_k = psi_base + pi + w_turn * dt_s;
                        wk    = w_turn;
                    elseif t_mod <= seg_cum(8)
                        psi_k = psi_base + 1.5*pi;
                        wk    = 0;
                    else
                        dt_s  = t_mod - seg_cum(8);
                        psi_k = psi_base + 1.5*pi + w_turn * dt_s;
                        wk    = w_turn;
                    end

                    psi_total     = psi_k + phase_rot;
                    Theta_true(k) = psi_total;
                    Vx_vec(k)     = v_n * cos(psi_total);
                    Vy_vec(k)     = v_n * sin(psi_total);
                    Ax_vec(k)     = -v_n * wk * sin(psi_total);
                    Ay_vec(k)     =  v_n * wk * cos(psi_total);
                end

                dx0_local = -Lx / 2;
                dy0_local = -H_rect / 2;
                X0_n = cx_n + dx0_local * cos(phase_rot) - dy0_local * sin(phase_rot);
                Y0_n = cy_n + dx0_local * sin(phase_rot) + dy0_local * cos(phase_rot);

                X_vec = zeros(N_steps, 1);
                Y_vec = zeros(N_steps, 1);
                X_vec(1) = X0_n;
                Y_vec(1) = Y0_n;
                for k = 1:N_steps-1
                    X_vec(k+1) = X_vec(k) + Vx_vec(k) * dt_imu + 0.5 * Ax_vec(k) * (dt_imu^2);
                    Y_vec(k+1) = Y_vec(k) + Vy_vec(k) * dt_imu + 0.5 * Ay_vec(k) * (dt_imu^2);
                end
                Z_vec = z_list(n) * ones(N_steps, 1);

                P_true = [X_vec, Y_vec, Z_vec];
                V_true = [Vx_vec, Vy_vec, Vz_vec];
                A_true = [Ax_vec, Ay_vec, Az_vec];

                trajectories = store_vehicle_state( ...
                    trajectories, n, time_vec, P_true, V_true, A_true, Theta_true);
            end

        % =================================================================
        % 类型 3: III级蜂窝型轨迹 (半径与高度幅度锁定在 80x80x8 基准不变，居中于 center_xy)
        % =================================================================
        case 3
            for n = 1:Vehicle_num
                R0    = (20 + 1.5 * n) * traj_scale_xy;
                Ar    = (5 + 0.2 * n)  * traj_scale_xy;
                w_r   = (0.03 + 0.002 * n) * v_rate;
                phi_r = n * (2*pi/Vehicle_num);

                dir_flag = (-1)^n;
                w_a      = (dir_flag * (0.015 + 0.001 * n)) * v_rate;
                phi_a    = n * (pi/2);

                Zc    = (4 + mod(n, 3) * 3.5) * scale_z;
                Az    = 2.0 * scale_z;
                w_z   = (0.04 + 0.003 * n) * v_rate;
                phi_z = n * (2*pi/Vehicle_num);

                P_true     = zeros(N_steps, 3);
                V_true     = zeros(N_steps, 3);
                A_true     = zeros(N_steps, 3);
                Theta_true = zeros(N_steps, 1);

                for k = 1:N_steps
                    t = (k - 1) * dt_imu;

                    R      = R0 + Ar * sin(w_r * t + phi_r);
                    R_dot  = Ar * w_r * cos(w_r * t + phi_r);
                    R_ddot = -Ar * w_r^2 * sin(w_r * t + phi_r);

                    alpha     = w_a * t + phi_a;
                    alpha_dot = w_a;

                    % 围绕场地中心 (center_xy, center_xy) 分布，轨迹幅度不随 env_range 改变
                    X = center_xy + R * cos(alpha);
                    Y = center_xy + R * sin(alpha);
                    Z = Zc + Az * sin(w_z * t + phi_z);

                    Vx = R_dot * cos(alpha) - R * alpha_dot * sin(alpha);
                    Vy = R_dot * sin(alpha) + R * alpha_dot * cos(alpha);
                    Vz = Az * w_z * cos(w_z * t + phi_z);

                    Ax     = (R_ddot - R * alpha_dot^2) * cos(alpha) ...
                        - (2 * R_dot * alpha_dot) * sin(alpha);
                    Ay     = (R_ddot - R * alpha_dot^2) * sin(alpha) ...
                        + (2 * R_dot * alpha_dot) * cos(alpha);
                    Az_acc = -Az * w_z^2 * sin(w_z * t + phi_z);

                    th_raw = atan2(Vy, Vx);
                    if k == 1
                        th_curr = th_raw;
                    else
                        diff    = th_raw - Theta_true(k - 1);
                        diff    = mod(diff + pi, 2*pi) - pi;
                        th_curr = Theta_true(k - 1) + diff;
                    end

                    P_true(k, :)  = [X, Y, Z];
                    V_true(k, :)  = [Vx, Vy, Vz];
                    A_true(k, :)  = [Ax, Ay, Az_acc];
                    Theta_true(k) = th_curr;
                end

                trajectories = store_vehicle_state( ...
                    trajectories, n, time_vec, P_true, V_true, A_true, Theta_true);
            end

        otherwise
            error('Unsupported trajectory_type: %d (must be 1, 2, or 3).', trajectory_type);
    end
end

% -------------------------------------------------------------------------
% 内部辅助函数: 统一组装单车轨迹与旋转矩阵 R_true
% -------------------------------------------------------------------------
function trajectories = store_vehicle_state( ...
        trajectories, n, time_vec, P_true, V_true, A_true, Theta_true)
    N_steps = numel(time_vec);
    v_name  = sprintf('V%d', n);

    trajectories.(v_name).Time_true  = time_vec;
    trajectories.(v_name).X_true     = P_true(:, 1);
    trajectories.(v_name).Y_true     = P_true(:, 2);
    trajectories.(v_name).Z_true     = P_true(:, 3);
    trajectories.(v_name).Vx_true    = V_true(:, 1);
    trajectories.(v_name).Vy_true    = V_true(:, 2);
    trajectories.(v_name).Vz_true    = V_true(:, 3);
    trajectories.(v_name).Theta_true = Theta_true;
    trajectories.(v_name).A_true     = A_true;

    R_true = zeros(3, 3, N_steps);
    for k = 1:N_steps
        th = Theta_true(k);
        R_true(:, :, k) = [
            cos(th), -sin(th), 0;
            sin(th),  cos(th), 0;
            0,       0,        1
        ];
    end
    trajectories.(v_name).R_true = R_true;
end