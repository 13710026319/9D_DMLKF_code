classdef CIF < handle
    % CIF - 9D Decentralized Cooperative Localization via DMV-CIF
    % 严格复现 Zhu & Kia (IEEE T-RO 2019) "Cooperative Localization Under Limited Connectivity" (DMV)
    % 状态定义：纯欧氏 9D 状态 [p(3); v(3); eul(3)]，其中 eul = [roll; pitch; yaw] (ZYX顺序)
    % 外部接口与 DEKF / CL_DEKF 保持一致，无工具箱依赖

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

        % 相对测距处理模式开关:
        %   1 (默认): 严格按论文逐条有向边 (i, j) 串行更新
        %   0:        工程简化模式，合并无向边双向独立测距为单条等效测距
        sequent_update_flag

        % DMV/CI 参数模式开关:
        %   'dmv' (默认): gamma = 1 (低保守 DMV)
        %   'ci':         gamma = 1 - omega (近似经典 CI 凸形式)
        gamma_mode

        % 分布式节点本地存储 (Sandbox)
        % Nodes{i} 仅维护自身信念: .p(3x1), .v(3x1), .eul(3x1), .R(3x3), .Sigma(9x9)
        Nodes
    end

    methods
        function obj = CIF(Vehicle_num, Anchor_num, anchors, dt_imu, p0, v0, R0, sequent_update_flag)
            % 构造函数：前 7 个形参与 DEKF / CL_DEKF 完全一致，第 8 个为可选开关
            if nargin < 8 || isempty(sequent_update_flag)
                sequent_update_flag = 1; % 默认严格按论文逐条串行更新
            end

            obj.Vehicle_num         = Vehicle_num;
            obj.Anchor_num          = Anchor_num;
            obj.anchors             = anchors;
            obj.dt_imu              = dt_imu;
            obj.g_vec               = [0; 0; -9.81];
            obj.sequent_update_flag = sequent_update_flag;
            obj.gamma_mode          = 'dmv';

            % 噪声参数 (与 DEKF / CL_DEKF 保持一致)
            obj.IMU_Sigma_a   = (0.07)^2 * eye(3);    % sigma_na = 0.07
            obj.IMU_Sigma_w   = (0.007)^2 * eye(3);   % sigma_nw = 0.007
            obj.UWB_sigma_anc = 0.1;                  % sigma_anc = 0.1
            obj.UWB_sigma_rel = 0.1;                  % sigma_rel = 0.1

            % 初始自协方差 (位置, 速度, 欧拉角)
            Sigma_0 = blkdiag((0.1^2)*eye(3), (0.1^2)*eye(3), ((pi/180)^2)*eye(3));

            % Section I: 初始化各节点本地信念 (不维护任何交叉协方差或关联因子)
            obj.Nodes = cell(Vehicle_num, 1);
            for i = 1:Vehicle_num
                eul_i = obj.wrap_pi(obj.rotm2eul_zyx(R0(:, :, i)));
                obj.Nodes{i}.p     = p0(3*i-2 : 3*i);
                obj.Nodes{i}.v     = v0(3*i-2 : 3*i);
                obj.Nodes{i}.eul   = eul_i;
                obj.Nodes{i}.R     = obj.eul2rotm_zyx(eul_i);
                obj.Nodes{i}.Sigma = Sigma_0;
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

                R_old = obj.eul2rotm_zyx(eul_old);
                [T_eul, J_Ra, J_Tw] = obj.euler_kinematics_jacobians(phi, th, psi, ai, wi, R_old);

                % 1) 欧氏空间标称状态积分 (Eq. 4-5)
                p_new   = p_old + tau * v_old + 0.5 * tau^2 * (R_old * ai + obj.g_vec);
                v_new   = v_old + tau * (R_old * ai + obj.g_vec);
                eul_new = obj.wrap_pi(eul_old + tau * (T_eul * wi));

                % 2) 状态转移雅可比 G_i (9x9) 与输入噪声映射矩阵 V_i (9x6)
                G_i = [I3,  tau * I3,  0.5 * tau^2 * J_Ra;
                       O3,  I3,        tau * J_Ra;
                       O3,  O3,        I3 + tau * J_Tw];

                V_i = [0.5 * tau^2 * R_old,  O3;
                       tau * R_old,          O3;
                       O3,                   tau * T_eul];

                R_proc = V_i * Q_local * V_i';

                % 3) 更新本地信念 (Eq. 6)
                obj.Nodes{i}.p   = p_new;
                obj.Nodes{i}.v   = v_new;
                obj.Nodes{i}.eul = eul_new;
                obj.Nodes{i}.R   = obj.eul2rotm_zyx(eul_new);

                P_new = G_i * obj.Nodes{i}.Sigma * G_i' + R_proc;
                obj.Nodes{i}.Sigma = 0.5 * (P_new + P_new');
            end
        end

        function update(obj, uwb_anc, uwb_rel)
            % 完整观测更新：先执行 Section III 锚点绝对更新，再执行 Section IV DMV 相对更新
            I_num = obj.Vehicle_num;
            I9    = eye(9);

            % =============================================================
            % Section III: Anchor Measurement Update (零通信标准本地 EKF, Eq. 7-12)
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

                if isempty(y_meas)
                    continue;
                end

                m   = length(y_meas);
                Q_i = (obj.UWB_sigma_anc^2) * eye(m);
                P_i = obj.Nodes{i}.Sigma;

                % 新息、新息协方差与卡尔曼增益 (Eq. 8-10)
                e_i = y_meas - y_pred;
                S_i = H_i * P_i * H_i' + Q_i;
                K_i = (P_i * H_i') / S_i;

                % 状态更新 + 欧拉角 [-pi, pi] wrap (Eq. 11)
                x_i_old = [obj.Nodes{i}.p; obj.Nodes{i}.v; obj.Nodes{i}.eul];
                x_i_new = x_i_old + K_i * e_i;
                x_i_new(7:9) = obj.wrap_pi(x_i_new(7:9));

                obj.Nodes{i}.p   = x_i_new(1:3);
                obj.Nodes{i}.v   = x_i_new(4:6);
                obj.Nodes{i}.eul = x_i_new(7:9);
                obj.Nodes{i}.R   = obj.eul2rotm_zyx(x_i_new(7:9));

                % Joseph 形式协方差更新 + 强制对称化 (等价于 Eq. 12)
                Temp = I9 - K_i * H_i;
                P_i_new = Temp * P_i * Temp' + K_i * Q_i * K_i';
                obj.Nodes{i}.Sigma = 0.5 * (P_i_new + P_i_new');
            end

            % =============================================================
            % Section IV: Relative Measurement Update (DMV, 成对通信, Eq. 13-29)
            % =============================================================
            R_rel = obj.UWB_sigma_rel^2;

            if obj.sequent_update_flag == 1
                % 模式 1 (默认): 严格按论文逐条处理所有激活有向边 (i, j)
                for i = 1:I_num
                    for j = 1:I_num
                        if j == i || isnan(uwb_rel(i, j))
                            continue;
                        end
                        obj.apply_dmv_pair(i, j, uwb_rel(i, j), R_rel);
                    end
                end
            else
                % 模式 0 (工程简化): 遍历无向边 (i < j)，将双向独立测距合并为单条等效测距
                for i = 1:I_num
                    for j = (i + 1):I_num
                        z_ij = uwb_rel(i, j);
                        z_ji = uwb_rel(j, i);
                        valid_ij = ~isnan(z_ij);
                        valid_ji = ~isnan(z_ji);

                        if valid_ij && valid_ji
                            z_eff = 0.5 * (z_ij + z_ji);
                            R_eff = 0.5 * R_rel;
                        elseif valid_ij
                            z_eff = z_ij;
                            R_eff = R_rel;
                        elseif valid_ji
                            z_eff = z_ji;
                            R_eff = R_rel;
                        else
                            continue;
                        end

                        obj.apply_dmv_pair(i, j, z_eff, R_eff);
                    end
                end
            end
        end
    end

    methods (Access = private)
        function apply_dmv_pair(obj, i, j, z_val, R_val)
            % 对车辆对 (i, j) 基于同一组更新前先验同步执行 DMV 更新，再统一就地覆写

            % 1) 暂存双方更新前信念 (确保 i 和 j 对同一量测均基于更新前先验)
            x_i_old = [obj.Nodes{i}.p; obj.Nodes{i}.v; obj.Nodes{i}.eul];
            x_j_old = [obj.Nodes{j}.p; obj.Nodes{j}.v; obj.Nodes{j}.eul];
            P_i_old = obj.Nodes{i}.Sigma;
            P_j_old = obj.Nodes{j}.Sigma;

            % 2) 一阶线性化与残差计算 (Eq. 14-16)
            delta = x_i_old(1:3) - x_j_old(1:3);
            d = norm(delta);
            if d < 1e-4, d = 1e-4; end
            u_ij = delta / d;

            H_i  = [ u_ij', zeros(1, 6)];
            H_j  = [-u_ij', zeros(1, 6)];
            e_ij = z_val - d;

            % 预计算标量方向方差投影 (非负保护)
            alpha_i = max(0.0, H_i * P_i_old * H_i');
            alpha_j = max(0.0, H_j * P_j_old * H_j');

            % 3) 车辆 i 的 DMV 更新 (Eq. 18-24)
            [x_i_new, P_i_new] = obj.dmv_single_update( ...
                x_i_old, P_i_old, H_i, alpha_i, alpha_j, e_ij, R_val);

            % 4) 车辆 j 的对称 DMV 更新 (Eq. 25-29，使用同一组旧先验与残差 e_ij)
            [x_j_new, P_j_new] = obj.dmv_single_update( ...
                x_j_old, P_j_old, H_j, alpha_j, alpha_i, e_ij, R_val);

            % 5) 统一就地覆写双方信念并同步旋转矩阵
            obj.Nodes{i}.p     = x_i_new(1:3);
            obj.Nodes{i}.v     = x_i_new(4:6);
            obj.Nodes{i}.eul   = x_i_new(7:9);
            obj.Nodes{i}.R     = obj.eul2rotm_zyx(x_i_new(7:9));
            obj.Nodes{i}.Sigma = P_i_new;

            obj.Nodes{j}.p     = x_j_new(1:3);
            obj.Nodes{j}.v     = x_j_new(4:6);
            obj.Nodes{j}.eul   = x_j_new(7:9);
            obj.Nodes{j}.R     = obj.eul2rotm_zyx(x_j_new(7:9));
            obj.Nodes{j}.Sigma = P_j_new;
        end

        function [x_new, P_new] = dmv_single_update(obj, x_self, P_self, H_self, alpha_self, alpha_other, e_ij, R_val)
            % 单车标量测距 DMV 权重优化与状态/协方差更新
            % 利用矩阵行列式引理：
            %   log det(P_bar(w)) - log det(P_self) = -9*log(w) + log(1 - alpha_self / (w * s(w)))
            % 其中 s(w) = alpha_self / w + alpha_other / (1 - w) + R_val / gamma(w)
            d_state = 9;
            use_ci_gamma = strcmpi(obj.gamma_mode, 'ci');

            % 1) 向量化粗网格预搜索 (避免 gamma = 1 非凸时陷入局部极小，且密集覆盖靠近 1 的区间)
            w_grid = [1e-3, 0.02, 0.05:0.05:0.90, 0.93, 0.96, 0.98, 0.99, 0.995, 0.999, 1 - 1e-5];
            J_grid = obj.eval_logdet_delta(w_grid, alpha_self, alpha_other, R_val, d_state, use_ci_gamma);
            [~, idx_min] = min(J_grid);

            % 2) 在最优粗网格邻域内使用 MATLAB 内置 fminbnd 精搜
            w_left  = w_grid(max(1, idx_min - 1));
            w_right = w_grid(min(length(w_grid), idx_min + 1));
            opts = optimset('TolX', 1e-6, 'Display', 'off');
            [w_opt, J_opt] = fminbnd(@(w) obj.eval_logdet_delta( ...
                w, alpha_self, alpha_other, R_val, d_state, use_ci_gamma), ...
                w_left, w_right, opts);

            % 3) 非退化边界校验：若 J_opt >= 0，则边界 w* = 1 更优，不执行更新 (det(P+) <= det(P-))
            if J_opt >= 0 || w_opt >= (1 - 1e-9)
                x_new = x_self;
                P_new = P_self;
                return;
            end

            % 4) 闭式 DMV 增益、状态更新与 Joseph 形式协方差更新 (Eq. 18, 19, 23, 24)
            if use_ci_gamma
                gamma_opt = 1.0 - w_opt;
            else
                gamma_opt = 1.0;
            end

            s_opt  = alpha_self / w_opt + alpha_other / (1.0 - w_opt) + R_val / gamma_opt;
            K_self = (P_self * H_self') / (w_opt * s_opt);

            x_new = x_self + K_self * e_ij;
            x_new(7:9) = obj.wrap_pi(x_new(7:9));

            % 严格对应原文 Eq. (18) 的 Joseph 形式，确保数值对称正定
            I9   = eye(9);
            Temp = I9 - K_self * H_self;
            P_new = Temp * (P_self / w_opt) * Temp' ...
                  + K_self * (alpha_other / (1.0 - w_opt) + R_val / gamma_opt) * K_self';
            P_new = 0.5 * (P_new + P_new');
        end

        function J = eval_logdet_delta(~, w, alpha_self, alpha_other, R_val, d_state, use_ci_gamma)
            % 计算标量测距下的 log det(P_bar(w)) - log det(P_self) (支持标量与向量输入 w)
            if use_ci_gamma
                gamma_val = 1.0 - w;
            else
                gamma_val = 1.0;
            end

            s_val = alpha_self ./ w + alpha_other ./ (1.0 - w) + R_val ./ gamma_val;
            ratio = alpha_self ./ (w .* s_val);
            % 数值保护，避免极端浮点下 1 - ratio <= 0
            one_minus_ratio = max(1e-15, 1.0 - ratio);
            J = -d_state .* log(w) + log(one_minus_ratio);
        end

        % =================================================================
        % 辅助函数：ZYX 欧拉角运动学、解析雅可比与角度归一化 (与 CL_DEKF 完全一致)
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
            wy  = w(2); wz = w(3);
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