clear
clc
close all

data = readtable('A.xlsx','ReadVariableNames',false);
data = table2array(data);
X = data(:, 1:12);
Y = data(:, 13:16);
split_data_me=0.4;
inputSize = 12;
hiddenLayerSize = [700, 1000, 1200];
outputSize = 4;
alpha = 0.0001; 
beta1 = 0.9;
beta2 = 0.999;
epsilon = 1e-6;
maxEpochs = 200;
batchSize = 256;
[Y_test_pred,weights,biases]=nn_me(X,Y,split_data_me,inputSize,hiddenLayerSize,outputSize,alpha,beta1,beta2,epsilon,maxEpochs,batchSize);




function [Y_test_pred,weights,biases]=nn_me(X,Y,split_data_me,inputSize,hiddenLayerSize,outputSize,alpha,beta1,beta2,epsilon,maxEpochs,batchSize)
mu_X = mean(X);
sigma_X = std(X);
X_scaled = (X - mu_X) ./ sigma_X;
mu_Y = mean(Y);
sigma_Y = std(Y);
Y_scaled = (Y - mu_Y) ./ sigma_Y;
numTrain = floor(split_data_me * size(X_scaled, 1));
indices = randperm(size(X_scaled, 1));
X_train = X_scaled(indices(1:numTrain), :);
Y_train = Y_scaled(indices(1:numTrain), :);
X_test = X_scaled((numTrain+1:end), :);
Y_test = Y_scaled((numTrain+1:end), :);
layerSizes = [inputSize, hiddenLayerSize, outputSize];
weights = cell(1, length(layerSizes)-1);
biases = cell(1, length(layerSizes)-1);
for i = 1:length(layerSizes)-1
    weights{i} = randn(layerSizes(i+1), layerSizes(i)) * sqrt(2/layerSizes(i)); % He initialization
    biases{i} = zeros(layerSizes(i+1), 1);
end
mW = cell(size(weights));
vW = cell(size(weights));
mB = cell(size(biases));
vB = cell(size(biases));
for i = 1:numel(weights)
    mW{i} = zeros(size(weights{i}));
    vW{i} = zeros(size(weights{i}));
    mB{i} = zeros(size(biases{i}));
    vB{i} = zeros(size(biases{i}));
end
for epoch = 1:maxEpochs
    for i = 1:batchSize:size(X_train, 1)
        batchIndices = i:min(i+batchSize-1, size(X_train, 1));
        XBatch = X_train(batchIndices, :);
        YBatch = Y_train(batchIndices, :);

        A = cell(1, length(layerSizes));
        A{1} = XBatch';
        for l = 2:length(layerSizes)-1
            Z = weights{l-1} * A{l-1} + biases{l-1};
            A{l} = max(0, Z);
        end
        Z = weights{end} * A{end-1} + biases{end};
        A{end} = Z;
        Yhat = A{end}';
        loss = mean(mean((YBatch - Yhat).^2));
        gradients_W = cell(size(weights));
        gradients_b = cell(size(biases));
        dA = 2 * (Yhat - YBatch) / size(YBatch, 1);
        dZ = dA';
        gradients_W{end} = dZ * A{end-1}';
        gradients_b{end} = sum(dZ, 2);
        for l = length(layerSizes)-2:-1:1
            dA = weights{l+1}' * dZ;
            dZ = dA .* (A{l+1} > 0);
            gradients_W{l} = dZ * A{l}';
            gradients_b{l} = sum(dZ, 2);
        end
        for l = 1:length(weights)
            mW{l} = beta1*mW{l} + (1-beta1)*gradients_W{l};
            vW{l} = beta2*vW{l} + (1-beta2)*(gradients_W{l}.^2);
            mHatW = mW{l} / (1 - beta1^epoch);
            vHatW = vW{l} / (1 - beta2^epoch);
            weights{l} = weights{l} - alpha * mHatW ./ (sqrt(vHatW) + epsilon);
            mB{l} = beta1*mB{l} + (1-beta1)*gradients_b{l};
            vB{l} = beta2*vB{l} + (1-beta2)*(gradients_b{l}.^2);
            mHatB = mB{l} / (1 - beta1^epoch);
            vHatB = vB{l} / (1 - beta2^epoch);
            biases{l} = biases{l} - alpha * mHatB ./ (sqrt(vHatB) + epsilon);
        end
    end
end
A_test = cell(1, length(layerSizes));
A_test{1} = X_test';
for l = 2:length(layerSizes)-1
    Z_test = weights{l-1} * A_test{l-1} + biases{l-1};
    A_test{l} = max(0, Z_test);
end
Z_test = weights{end} * A_test{end-1} + biases{end};
A_test{end} = Z_test;
Y_test_pred = A_test{end}';
for i = 1:3
    figure;
    plot(Y_test(:, i), 'r');
    hold on;
    plot(Y_test_pred(:, i), 'b');
    title(['U' num2str(i)]);
    legend('True', 'Predicted');
    xlabel('Samples');
    ylabel(['Action ' num2str(i) ' Value']);
    hold off;
end
end