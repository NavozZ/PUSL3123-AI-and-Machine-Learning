clear;
clc;


%  Basic configuration settings for sampling,windowing and user count
Fs = 30;              
num_users = 10;        
WINDOW_SIZE = 60;      
OVERLAP = 30;          
step = WINDOW_SIZE - OVERLAP;

%  storing final results
all_features = [];
all_labels = [];

disp('Starting feature extraction ');


%  Processing each user data sets

for user_id = 1:num_users
     
    file_fd = sprintf('U%dNW_FD.csv', user_id);
    file_md = sprintf('U%dNW_MD.csv', user_id);
    
    data_fd = readmatrix(file_fd);
    data_md = readmatrix(file_md);
   
    all_data = [data_fd; data_md];

    accel = all_data(:, 1:3);

    
    %  High-pass filtering to remove drifting
    Fcut = 0.5;
    [b, a] = butter(4, Fcut / (Fs/2), 'high');
    filtered_acc = filtfilt(b, a, accel);

   
    %  Sliding window with feature extraction
    for start_idx = 1:step:(size(filtered_acc,1) - WINDOW_SIZE + 1)

        window = filtered_acc(start_idx : start_idx + WINDOW_SIZE - 1, :);

        feat_mean = mean(window);
        feat_std = std(window);
        feat_max = max(window);
        feat_min = min(window);

        feat_median = median(window);
        feat_rms = rms(window);
        feat_range = feat_max - feat_min;

        feat_skew = skewness(window);
        feat_kurt = kurtosis(window);

        Q1 = prctile(window, 25);
        Q3 = prctile(window, 75);
        feat_iqr = Q3 - Q1;

        smv = sqrt(sum(window.^2, 2)); 
        smv_mean = mean(smv);
        smv_std = std(smv);
        smv_max = max(smv);

        % See how much the axes move together
        R = corrcoef(window);
        corr_xy = R(1,2);
        corr_xz = R(1,3);
        corr_yz = R(2,3);

        % Look at how the signal changes from point to point
        diff_win = diff(window);
        diff_mean = mean(abs(diff_win));
        diff_std = std(diff_win);

        % ZCR and energy
        zcr_vals = zeros(1,3);
        for axis = 1:3
            zcr_vals(axis) = sum(abs(diff(sign(window(:,axis))))) / (2 * WINDOW_SIZE);
        end

        win_energy = sum(window.^2) / WINDOW_SIZE;
        total_energy = sum(win_energy);

        % Looking at the signal in the frequency domain
        Y = fft(window(:,3));
        P2 = abs(Y / WINDOW_SIZE);
        P1 = P2(1 : WINDOW_SIZE/2+1);
        P1(2:end-1) = 2 * P1(2:end-1);

        f = Fs * (0:(WINDOW_SIZE/2)) / WINDOW_SIZE;

        fft_peak = max(P1);
        [~, idx] = max(P1);
        dom_freq = f(idx);

        psd_norm = P1 / (sum(P1) + eps);
        spec_entropy = -sum(psd_norm .* log2(psd_norm + eps));

        low_band  = sum(P1(f>=0 & f<1));
        mid_band  = sum(P1(f>=1 & f<3));
        high_band = sum(P1(f>=3));
        total_pow = sum(P1) + eps;

        low_ratio = low_band / total_pow;
        mid_ratio = mid_band / total_pow;

        % Complexity measures
        mad_vals = mad(window, 1);
        mad_mean = mean(mad_vals);

        samp_en = approximate_sample_entropy(window(:,3), 2, 0.2 * std(window(:,3)));

        % Making the final feature set
        feat_vec = [ ...
            feat_mean, feat_std, feat_max, feat_min, ...       
            feat_median, feat_rms, feat_range, ...              
            feat_skew, feat_kurt, ...                           
            feat_iqr, smv_mean, smv_std, smv_max, ...           
            corr_xy, corr_xz, corr_yz, ...                      
            diff_mean, diff_std, ...                            
            zcr_vals, total_energy, ...                         
            fft_peak, dom_freq, spec_entropy, ...               
            low_ratio, mid_ratio, ...                           
            mad_mean, samp_en ];

        % Store results
        all_features = [all_features; feat_vec];
        all_labels = [all_labels; user_id];
    end

    disp(['Finished User ', num2str(user_id), ' | Windows generated: ', num2str(sum(all_labels == user_id))]);
end

X = all_features;
Y = all_labels;

save('features_labels.mat', 'X', 'Y');

disp(['Number of features: ', num2str(size(X,2))]);
disp(['Total samples (windows): ', num2str(size(X,1))]);


%% Function to calculate sample entropy
function s = approximate_sample_entropy(signal, m, r)

    N = length(signal);
    if N < m + 1
        s = 0;
        return;
    end

    Tm  = zeros(N-m, m);
    Tm1 = zeros(N-m-1, m+1);

    for i = 1:N-m
        Tm(i,:) = signal(i:i+m-1);
    end

    for i = 1:N-m-1
        Tm1(i,:) = signal(i:i+m);
    end

    A = 0; B = 0;

    for i = 1:min(size(Tm,1), 50)

        dist_m = max(abs(Tm - Tm(i,:)), [], 2);
        B = B + sum(dist_m <= r) - 1;

        if i <= size(Tm1,1)
            dist_m1 = max(abs(Tm1 - Tm1(i,:)), [], 2);
            A = A + sum(dist_m1 <= r) - 1;
        end
    end

    if A == 0 || B == 0
        s = 0;
    else
        s = -log(A / (B + eps));
    end
end
