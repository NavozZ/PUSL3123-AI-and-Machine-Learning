clear all; close all; clc;

NUM_USERS = 10;

disp('Starting EER Calculation for FFMLP Baseline...');

load('baseline_results.mat'); 

X = features'; 
T = ind2vec(labels');
test_indices = tr.testInd;
X_test = X(:, test_indices);
T_test = T(:, test_indices);

user_eers = zeros(1, NUM_USERS);
all_far = [];
all_frr = [];

for u = 1:NUM_USERS
    % See how confident the network is on this user's data
    user_index = u;
    
    % See how confident the network is for every test sample
    A = net(X_test); 
    
    % Score of the current user
    scores = A(user_index, :);
    
    % Mark samples as genuine (1) or impostor (0)
    target_vector = T_test(user_index, :);
    
    % FAR and FRR calculations
    if sum(target_vector == 1) < 10 || sum(target_vector == 0) < 10 
        continue; 
    end

    thresholds = linspace(min(scores), max(scores), 100);
    FAR = zeros(size(thresholds));
    FRR = zeros(size(thresholds));

    for i = 1:length(thresholds)
        thresh = thresholds(i);
        
        predictions = scores >= thresh;
        
        % Genuine trials
        genuine_predictions = predictions(target_vector == 1);
        FRR(i) = 1 - (sum(genuine_predictions == 1) / sum(target_vector == 1));
        
        % Impostor trials
        impostor_predictions = predictions(target_vector == 0);
        FAR(i) = sum(impostor_predictions == 1) / sum(target_vector == 0);
    end
    
    % Find Equal Error Rate where FAR and FRR are close
    [~, EER_index] = min(abs(FAR - FRR));
    user_eers(u) = (FAR(EER_index) + FRR(EER_index)) / 2;
    all_far = [all_far, FAR(EER_index)];
    all_frr = [all_frr, FRR(EER_index)];
end

ffmlp_avg_eer = mean(user_eers(user_eers > 0)); 
ffmlp_avg_far = mean(all_far);
ffmlp_avg_frr = mean(all_frr);

disp(['Average EER: ', num2str(ffmlp_avg_eer * 100), '%']);
disp(['Average FAR at EER: ', num2str(ffmlp_avg_far * 100), '%']);
disp(['Average FRR at EER: ', num2str(ffmlp_avg_frr * 100), '%']);

save('ffmlp_eer_results.mat', 'ffmlp_avg_eer', 'ffmlp_avg_far', 'ffmlp_avg_frr');