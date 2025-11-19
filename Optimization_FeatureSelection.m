clear; clc;
load('features_labels.mat');
Y_cat = categorical(Y); 
X_original = X;

disp('Final Optimization: Using Top 35 Features');
disp('Using ReliefF Feature Selection + Bayesian Optimization');


%Feature Selection
disp('Performing Feature Selection with ReliefF');
num_features_to_select = 35; 

[ranks, weights] = relieff(X, Y, 10); 
selected_features = ranks(1:num_features_to_select);

X_selected = X(:, selected_features);
disp(['Selected top ', num2str(num_features_to_select), ' features from 53.']);

%Data Split (70% Train / 30% Test)
cv = cvpartition(Y_cat, 'Holdout', 0.3);
idxTrain = training(cv);
idxTest = test(cv);

XTrain = X_selected(idxTrain, :);
YTrain = Y_cat(idxTrain);
XTest = X_selected(idxTest, :);
YTest = Y_cat(idxTest);

%Bayesian Hyperparameter Optimization
% Define optimization options
opts = struct('Optimizer', 'bayesopt', ...
              'AcquisitionFunctionName', 'expected-improvement-plus', ...
              'MaxObjectiveEvaluations', 30, ... 
              'ShowPlots', false, ...
              'Verbose', 1);

% Optimize FFMLP (fitcnet handles this automatically)
net_optimized = fitcnet(XTrain, YTrain, ...
    'OptimizeHyperparameters', {'LayerSizes', 'Activations', 'Lambda', 'LayerWeightsInitializer'}, ...
    'HyperparameterOptimizationOptions', opts, ...
    'Standardize', true);

disp('Optimization Complete!');

%Evaluate Final Optimized Model
YPred = predict(net_optimized, XTest);

% Overall Accuracy
optimized_accuracy = sum(YPred == YTest) / length(YTest) * 100;

disp(['[FINAL ACCURACY]: ', num2str(optimized_accuracy, '%.4f'), '%']);


%Authentication Metrics
C = confusionmat(YTest, YPred);
num_users = length(categories(Y_cat));
FRR_per_user = zeros(num_users, 1);
FAR_per_user = zeros(num_users, 1);

for i = 1:num_users
    TP = C(i, i);
    FN = sum(C(i, :)) - TP;
    FP = sum(C(:, i)) - TP;
    TN = sum(sum(C)) - TP - FN - FP;
    
    FRR_per_user(i) = FN / (TP + FN); 
    FAR_per_user(i) = FP / (FP + TN); 
end

optimized_FRR_avg = mean(FRR_per_user) * 100;
optimized_FAR_avg = mean(FAR_per_user) * 100;
optimized_EER_approx = (optimized_FAR_avg + optimized_FRR_avg) / 2;

disp('Final Authentication Performance');
disp(['Average False Rejection Rate (FRR): ', num2str(optimized_FRR_avg, '%.4f'), '%']);
disp(['Average False Acceptance Rate (FAR): ', num2str(optimized_FAR_avg, '%.4f'), '%']);
disp(['Approximate Equal Error Rate (EER): ', num2str(optimized_EER_approx, '%.4f'), '%']);

disp('Optimized Hyperparameters');
disp(['Layer Sizes: ', mat2str(net_optimized.LayerSizes)]);
disp(['Activations: ', net_optimized.Activations]);
disp(['Lambda (Regularization): ', num2str(net_optimized.RegularizationStrength)]);

save('final_optimized_results_features.mat', 'net_optimized', 'optimized_accuracy', 'optimized_FRR_avg', 'optimized_FAR_avg');