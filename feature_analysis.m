clear all; close all; clc;
rng(42);

% Basic settings
NUM_USERS = 10;               
FEATURE_INDEX_TO_PLOT = 1;             
FEATURE_NAME = 'Mean Acceleration (X-axis)';

% Load the features and labels from phase 1
load('features_labels.mat'); 
disp(['Loaded dataset with ', num2str(size(X, 2)), ' features.']);

%% Check how features differ between users
feature_data = X(:, FEATURE_INDEX_TO_PLOT);

% Create user labels for the boxplot
group_labels = cell(size(Y));
for u = 1:NUM_USERS
    group_labels(Y == u) = {['User ', num2str(u)]};
end

figure(1);
boxplot(feature_data, group_labels);
title(['Feature Uniqueness: ', FEATURE_NAME]);
xlabel('User ID');
ylabel(['Feature Value (Index ', num2str(FEATURE_INDEX_TO_PLOT), ')']);
grid on;

disp('Figure 1 (Feature Uniqueness) done.');
saveas(figure(1), 'feature_uniqueness_boxplot.png');

%% Day1 vs Day2 analysis
disp('Starting Session Variability Analysis...');

% Prepare space to save mean values for Day1 and Day2
mean_features_by_session = zeros(NUM_USERS, 2);

for u = 1:NUM_USERS
    % Loading day 1 data
    data_fd = readmatrix(sprintf('U%dNW_FD.csv', u));
    accel_fd = data_fd(:, 1:3);
    
    % Loading day 2 data
    data_md = readmatrix(sprintf('U%dNW_MD.csv', u));
    accel_md = data_md(:, 1:3);

    % Average X-axis acceleration
    mean_features_by_session(u, 1) = mean(accel_fd(:, 1)); 
    mean_features_by_session(u, 2) = mean(accel_md(:, 1)); 
end

% Plot session variability
figure(2);
bar(mean_features_by_session);
title('Session Variability: Mean X-Acceleration');
xlabel('User ID');
ylabel('Mean X-Acceleration');
legend('Day 1 (FD)', 'Day 2 (MD)');
grid on;

disp('Figure 2 (Session Variability) done.');
saveas(figure(2), 'session_variability_barchart.png');

% Compare Day1 vs Day2 for all users
[h, p, ci, stats] = ttest(mean_features_by_session(:,1), mean_features_by_session(:,2));

disp('Testing if feature differs between Day 1 and Day 2');
disp(['P-Value (FD vs MD mean X): ', num2str(p)]);
if p > 0.05
    disp('No significant change.');
else
    disp('Significant change detected.');
end

