classdef CL_DEKF < handle
    % CL_DEKF - 9D Decentralized Cooperative Localization EKF
    % 严格复现 Recursive Decentralized Collaborative Localizationfor Sparsely Communicating Robot 
    % 状态定义：纯欧氏 9D 状态 [p(3); v(3); eul(3)]，其中 eul = [roll; pitch; yaw] (ZYX顺序)
    % 外部接口与 DEKF 保持一致，无工具箱依赖

    properties
        Vehicle_num
        Anchor_num
        anchors
        dt_imu
        g_vec

        IMU_Sigma_a
        IMU_Sigma_w
        UWB_sigma_anc
        UWB_sigma_rel

        % 分布式节点本地存储 (Sandbox)
        % Nodes{i} 包含: .p(3x1), .v(3x1), .eul(3x1), .R(3x3), .Sigma(9x9), .sigma{N,1}(9x9)
        Nodes
    end

    methods
        function obj = CL_DEKF(Vehicle_num, Anchor_num, anchors, dt_imu, p0, v0, R0)
            % 构造函数：保留必要形参，与 DEKF 接口兼容，噪声参数保持完全一致
            obj.Vehicle_num = Vehicle_num;
            obj.Anchor_num  = Anchor_num;
            obj.anchors     = anchors;
            obj.dt_imu      = dt_imu;
            obj.g_vec       = [0; 0; -9.81];

            % 噪声参数 (与 DEKF 保持一致)
            obj.IMU_Sigma_a   = (0.07)^2 * eye(3);    % sigma_na = 0.07
            obj.IMU_Sigma_w   = (0.007)^2 * eye(3);   % sigma_nw = 0.007
            obj.UWB_sigma_anc = 0.1;                  % sigma_anc = 0.1
            obj.UWB_sigma_rel = 0.1;                  % sigma_rel = 0.1

            % 初始自协方差 (位置, 速度, 欧拉角)
            Sigma_0 = blkdiag((0.1^2)*eye(3), (0.1^2)*eye(3), ((pi/180)^2)*eye(3));

            % Section I: 初始化各节点本地状态、自协方差及 N-1 个关联因子 (Eq. 2)
            obj.Nodes = cell(Vehicle_num, 1);
            for i = 1:Vehicle_num
                eul_i = obj.wrap_pi(obj.rotm2eul_zyx(R0(:, :, i)));
                obj.Nodes{i}.p     = p0(3*i-2 : 3*i);
                obj.Nodes{i}.v     = v0(3*i-2 : 3*i);
                obj.Nodes{i}.eul   = eul_i;
                obj.Nodes{i}.R     = obj.eul2rotm_zyx(eul_i);
                obj.Nodes{i}.Sigma = Sigma_0;

                % 初始化跨节点相关性因子 sigma_ij = 0_{9x9} (j ~= i)
                obj.Nodes{i}.sigma = cell(Vehicle_num, 1);
                for j = 1:Vehicle_num
                    if j ~= i
                        obj.Nodes{i}.sigma{j} = zeros(9, 9);
                    end
                end
            end
        end

        function predict(obj, acc_m, gyro_m)
            % Section II: 本地独立 IMU 预测步 (零通信, Eq. 4-6)
            tau     = obj.dt_imu;
            I3      = eye(3);
            O3      = zeros(3);
            Q_local = blkdiag(obj.IMU_Sigma_a, obj.IMU_Sigma_w);

            for i = 1:obj.Vehicle_num
                ai      = acc_m(:, i);
                wi      = gyro_m(:, i);
                p_old   = obj.Nodes{i}.p;
                v_old   = obj.Nodes{i}.v;
                eul_old = obj.Nodes{i}.eul;

                phi = eul_old(1);
                th  = eul_old(2);
                psi = eul_old(3);

                % 当前旋转矩阵 R(eul) 与欧拉角速率变换矩阵 T(eul)
                R_old = obj.eul2rotm_zyx(eul_old);
                [T_eul, J_Ra, J_Tw] = obj.euler_kinematics_jacobians(phi, th, psi, ai, wi, R_old);

                % 1) 欧氏空间标称状态积分 (Eq. 4)
                p_new   = p_old + tau * v_old + 0.5 * tau^2 * (R_old * ai + obj.g_vec);
                v_new   = v_old + tau * (R_old * ai + obj.g_vec);
                eul_new = obj.wrap_pi(eul_old + tau * (T_eul * wi));

                % 2) 线性化状态转移雅可比 G_i (9x9) 与过程噪声映射矩阵 W_i (9x6)
                G_i = [I3,  tau * I3,  0.5 * tau^2 * J_Ra;
                       O3,  I3,        tau * J_Ra;
                       O3,  O3,        I3 + tau * J_Tw];

                W_i = [0.5 * tau^2 * R_old,  O3;
                       tau * R_old,          O3;
                       O3,                   tau * T_eul];

                R_proc = W_i * Q_local * W_i';

                % 3) 更新本地状态、自协方差与全部关联因子 (Eq. 5-6)
                obj.Nodes{i}.p   = p_new;
                obj.Nodes{i}.v   = v_new;
                obj.Nodes{i}.eul = eul_new;
                obj.Nodes{i}.R   = obj.eul2rotm_zyx(eul_new);

                Sigma_new = G_i * obj.Nodes{i}.Sigma * G_i' + R_proc;
                obj.Nodes{i}.Sigma = 0.5 * (Sigma_new + Sigma_new');

                for j = 1:obj.Vehicle_num
                    if j ~= i
                        obj.Nodes{i}.sigma{j} = G_i * obj.Nodes{i}.sigma{j};
                    end
                end
            end
        end

        function update(obj, uwb_anc, uwb_rel)
            % 完整观测更新：先执行 Section III 私有观测更新，再执行 Section IV 相对观测更新
            I_num = obj.Vehicle_num;
            I9    = eye(9);

            % =============================================================
            % Section III: Private Measurement Update (锚点 UWB, 零通信, Eq. 8-15)
            % =============================================================
            for i = 1:I_num
                p_i = obj.Nodes{i}.p;

                y_meas = [];
                y_pred = [];
                H_i    = [];

                for k = 1:obj.Anchor_num
                    z = uwb_anc(i, k);
                    if ~isnan(z)
                        delta = p_i - obj.anchors(k, :)';
                        d = norm(delta);
                        if d < 1e-4, d = 1e-4; end

                        y_meas = [y_meas; z];
                        y_pred = [y_pred; d];

                        H_row = zeros(1, 9);
                        H_row(1:3) = (delta / d)';
                        H_i = [H_i; H_row];
                    end
                end

                % 若该车当前无锚点观测，跳过 (保留预测值)
                if isempty(y_meas)
                    continue;
                end

                m = length(y_meas);
                Q_i     = (obj.UWB_sigma_anc^2) * eye(m);
                Sigma_i = obj.Nodes{i}.Sigma;

                % 1) 新息、新息协方差与卡尔曼增益 (Eq. 9-11)
                e_i = y_meas - y_pred;
                S_i = H_i * Sigma_i * H_i' + Q_i;
                K_i = (Sigma_i * H_i') / S_i;

                % 2) 欧氏状态更新 + 欧拉角 [-pi, pi] wrap (Eq. 12)
                x_i_old = [obj.Nodes{i}.p; obj.Nodes{i}.v; obj.Nodes{i}.eul];
                x_i_new = x_i_old + K_i * e_i;
                x_i_new(7:9) = obj.wrap_pi(x_i_new(7:9));

                obj.Nodes{i}.p   = x_i_new(1:3);
                obj.Nodes{i}.v   = x_i_new(4:6);
                obj.Nodes{i}.eul = x_i_new(7:9);
                obj.Nodes{i}.R   = obj.eul2rotm_zyx(x_i_new(7:9));

                % 3) Joseph 形式自协方差更新 + 对称化 (等价于 Eq. 13)
                M_priv = I9 - K_i * H_i;
                Sigma_i_new = M_priv * Sigma_i * M_priv' + K_i * Q_i * K_i';
                obj.Nodes{i}.Sigma = 0.5 * (Sigma_i_new + Sigma_i_new');

                % 4) 本地左乘更新全部关联因子 (Eq. 14-15)
                for j = 1:I_num
                    if j ~= i
                        obj.Nodes{i}.sigma{j} = M_priv * obj.Nodes{i}.sigma{j};
                    end
                end
            end

            % =============================================================
            % Section IV: Relative Measurement Update (车间双向独立 UWB, 成对通信, Eq. 16-33)
            % 逐条处理激活有向边 (i, j)，就地覆盖 (in-place overwrite)
            % =============================================================
            I18   = eye(18);
            Q_rel = obj.UWB_sigma_rel^2;

            for i = 1:I_num
                for j = 1:I_num
                    if j == i || isnan(uwb_rel(i, j))
                        continue;
                    end

                    % --- 暂存当前边更新前的状态与自协方差 (确保 M_rel 使用更新前自协方差) ---
                    x_i_old      = [obj.Nodes{i}.p; obj.Nodes{i}.v; obj.Nodes{i}.eul];
                    x_j_old      = [obj.Nodes{j}.p; obj.Nodes{j}.v; obj.Nodes{j}.eul];
                    Sigma_ii_old = obj.Nodes{i}.Sigma;
                    Sigma_jj_old = obj.Nodes{j}.Sigma;

                    % 1) 成对交换并重构精确交叉协方差 (Eq. 17)
                    Sigma_ij_old = obj.Nodes{i}.sigma{j} * (obj.Nodes{j}.sigma{i})';
                    Sigma_ji_old = Sigma_ij_old';

                    % 2) 两机精确联合 EKF 更新 (Eq. 18-27)
                    delta = x_i_old(1:3) - x_j_old(1:3);
                    d = norm(delta);
                    if d < 1e-4, d = 1e-4; end
                    u_ij = delta / d;

                    F_i = zeros(1, 9); F_i(1:3) =  u_ij';
                    F_j = zeros(1, 9); F_j(1:3) = -u_ij';
                    F_a = [F_i, F_j];

                    e_ij = uwb_rel(i, j) - d;

                    Sigma_aa_old = [Sigma_ii_old, Sigma_ij_old;
                                    Sigma_ji_old, Sigma_jj_old];

                    S_ij = F_a * Sigma_aa_old * F_a' + Q_rel;
                    K_a  = (Sigma_aa_old * F_a') / S_ij;   % 18x1 联合增益 [K_i; K_j]
                    K_i  = K_a(1:9, :);
                    K_j  = K_a(10:18, :);

                    % 两机欧氏状态更新 + 欧拉角 [-pi, pi] wrap (Eq. 23-24)
                    x_i_new = x_i_old + K_i * e_ij;
                    x_j_new = x_j_old + K_j * e_ij;
                    x_i_new(7:9) = obj.wrap_pi(x_i_new(7:9));
                    x_j_new(7:9) = obj.wrap_pi(x_j_new(7:9));

                    % 两机联合协方差 Joseph 形式更新 + 强制对称化 (等价于 Eq. 25-27)
                    Temp_a       = I18 - K_a * F_a;
                    Sigma_aa_new = Temp_a * Sigma_aa_old * Temp_a' + K_a * Q_rel * K_a';
                    Sigma_aa_new = 0.5 * (Sigma_aa_new + Sigma_aa_new');

                    Sigma_ii_new = 0.5 * (Sigma_aa_new(1:9, 1:9)     + Sigma_aa_new(1:9, 1:9)');
                    Sigma_jj_new = 0.5 * (Sigma_aa_new(10:18, 10:18) + Sigma_aa_new(10:18, 10:18)');
                    Sigma_ij_new = Sigma_aa_new(1:9, 10:18);

                    % 3) 交叉协方差因子重拆分 (Eq. 28)
                    sigma_ij_new = Sigma_ij_new;
                    sigma_ji_new = I9;

                    % 4) 非参与第三方车辆 k \notin {i, j} 的近似缩放更新 (Eq. 31-33)
                    %    严格使用更新前的 Sigma_ii_old, Sigma_jj_old 并采用线性右除 (Section V)
                    M_i_rel = Sigma_ii_new / Sigma_ii_old;
                    M_j_rel = Sigma_jj_new / Sigma_jj_old;

                    for k = 1:I_num
                        if k ~= i && k ~= j
                            obj.Nodes{i}.sigma{k} = M_i_rel * obj.Nodes{i}.sigma{k};
                            obj.Nodes{j}.sigma{k} = M_j_rel * obj.Nodes{j}.sigma{k};
                        end
                    end

                    % 5) 就地覆写车辆 i 与 j 的状态、自协方差及成对关联因子
                    obj.Nodes{i}.p     = x_i_new(1:3);
                    obj.Nodes{i}.v     = x_i_new(4:6);
                    obj.Nodes{i}.eul   = x_i_new(7:9);
                    obj.Nodes{i}.R     = obj.eul2rotm_zyx(x_i_new(7:9));
                    obj.Nodes{i}.Sigma = Sigma_ii_new;

                    obj.Nodes{j}.p     = x_j_new(1:3);
                    obj.Nodes{j}.v     = x_j_new(4:6);
                    obj.Nodes{j}.eul   = x_j_new(7:9);
                    obj.Nodes{j}.R     = obj.eul2rotm_zyx(x_j_new(7:9));
                    obj.Nodes{j}.Sigma = Sigma_jj_new;

                    obj.Nodes{i}.sigma{j} = sigma_ij_new;
                    obj.Nodes{j}.sigma{i} = sigma_ji_new;
                end
            end
        end

        % =================================================================
        % 辅助函数：ZYX 欧拉角运动学、解析雅可比与角度归一化 (零工具箱依赖)
        % =================================================================
        function [T_eul, J_Ra, J_Tw] = euler_kinematics_jacobians(~, phi, th, psi, a, w, R)
            sp = sin(phi); cp = cos(phi);
            st = sin(th);  ct = cos(th);
            sy = sin(psi); cy = cos(psi);

            % 俯仰角接近 +-pi/2 时的奇异性保护
            if abs(ct) < 1e-4
                if ct >= 0, ct = 1e-4; else, ct = -1e-4; end
            end
            tt = st / ct;

            % 1) 机体系角速度 -> 欧拉角速率变换矩阵 T(phi, theta)
            T_eul = [1,  sp * tt,  cp * tt;
                     0,  cp,      -sp;
                     0,  sp / ct,  cp / ct];

            % 2) d(R(eul) * a) / d(eul) 解析雅可比 (3x3)
            dR_dphi = [zeros(3, 1), R(:, 3), -R(:, 2)];
            dR_dth  = [-cy * st,  cy * ct * sp,  cy * ct * cp;
                       -sy * st,  sy * ct * sp,  sy * ct * cp;
                       -ct,      -st * sp,      -st * cp];
            dR_dpsi = [-R(2, :);
                        R(1, :);
                        zeros(1, 3)];

            J_Ra = [dR_dphi * a,  dR_dth * a,  dR_dpsi * a];

            % 3) d(T(eul) * w) / d(eul) 解析雅可比 (3x3)
            wy = w(2); wz = w(3);
            s_w = sp * wy + cp * wz;
            c_w = cp * wy - sp * wz;

            J_Tw = [c_w * tt,  s_w / (ct^2),         0;
                   -s_w,       0,                    0;
                    c_w / ct,  s_w * st / (ct^2),    0];
        end

        function R = eul2rotm_zyx(~, eul)
            % ZYX 欧拉角 [roll; pitch; yaw] -> 旋转矩阵 R = Rz(psi)*Ry(th)*Rx(phi)
            phi = eul(1); th = eul(2); psi = eul(3);
            sp = sin(phi); cp = cos(phi);
            st = sin(th);  ct = cos(th);
            sy = sin(psi); cy = cos(psi);

            R = [cy*ct,  cy*st*sp - sy*cp,  cy*st*cp + sy*sp;
                 sy*ct,  sy*st*sp + cy*cp,  sy*st*cp - cy*sp;
                -st,     ct*sp,             ct*cp];
        end

        function eul = rotm2eul_zyx(~, R)
            % 旋转矩阵 R -> ZYX 欧拉角 [roll; pitch; yaw]
            r31 = max(-1.0, min(1.0, -R(3, 1)));
            th  = asin(r31);

            if abs(cos(th)) > 1e-6
                phi = atan2(R(3, 2), R(3, 3));
                psi = atan2(R(2, 1), R(1, 1));
            else
                % 万向锁退化分支保护
                phi = 0.0;
                psi = atan2(-R(1, 2), R(2, 2));
            end
            eul = [phi; th; psi];
        end

        function ang = wrap_pi(~, ang)
            % 将任意角度归一化至 [-pi, pi)
            ang = mod(ang + pi, 2 * pi) - pi;
        end
    end
end