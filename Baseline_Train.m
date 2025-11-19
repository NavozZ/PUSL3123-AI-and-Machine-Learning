   
    clear all; close all; clc;
    
    % Load feature data
    load('features_labels.mat'); 
    features = X; 
    labels = Y; 
    
    % Set up data before processing
    X_nn = features'; 
    T = ind2vec(labels'); 
    
    % Adjust parameters to see basic performance 
    rng(42);
    net = feedforwardnet(10);
    net.trainParam.epochs = 3;
    
    
    % Train the network (70% training, 15% validation, 15% testing)
    [net, tr] = train(net, X_nn, T);
    
    % Calculate Metrics on the test set
    test_indices = tr.testInd;
    X_test = X_nn(:, test_indices);
    T_test = T(:, test_indices);
    Y_test = net(X_test);
    
    [~, cm, ~, ~] = confusion(T_test, Y_test);
    accuracy = sum(diag(cm)) / sum(cm(:));
    error_rate = 1 - accuracy;
    
    disp(['Overall Classification Accuracy: ', num2str(accuracy * 100), '%']);
    disp(['Classification Error Rate: ', num2str(error_rate * 100), '%']);
    
    baseline_accuracy = accuracy;
    baseline_cm = cm;
    save('baseline_results.mat', 'baseline_accuracy', 'baseline_cm', 'tr', 'net', 'features', 'labels');