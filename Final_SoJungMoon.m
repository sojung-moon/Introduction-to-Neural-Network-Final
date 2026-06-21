% Introduction to Neural Networks - Final Project 2026

function project()

close all; clc;
rng(2024);

sampleSizes   = [50 100 200 -1];   % training set sizes to test
numNetworks   = 10;     % how many networks we train per "committee"
hiddenUnits   = 8;       % number of hidden neurons in our network
maxEpochs     = 150;     % max number of training iterations allowed
testFraction  = 0.25;    % we hold out 25% of the data for testing
lambdaChoices = [0.001 0.005 0.01 0.05 0.1 0.5 1];  % values of lambda

% make a folder to save results
if ~exist('results', 'dir')
    mkdir results
end

datasetNames = {'Pima', 'Heart'};   % loop over both datasets

% This will hold every single generated results
allResults = {};

for datasetNumber = 1:2

    if datasetNumber == 1
        fprintf('\n========== PIMA DIABETES DATASET ==========\n');
        rawData = readDataFile('data/pima-indians-diabetes.csv', 9);

        X = rawData(:, 1:8);   % first 8 columns = input features
        y = rawData(:, 9);     % last column = the answer (0 or 1)

        columnsWithMissingZeros = [2 3 4 5 6];
        for c = columnsWithMissingZeros
            thisColumn = X(:, c);
            missingSpots = (thisColumn == 0);
            thisColumn(missingSpots) = median(thisColumn(~missingSpots));
            X(:, c) = thisColumn;
        end

    else
        fprintf('\n========== HEART DISEASE DATASET ==========\n');

        rawData = readDataFile('data/heart_disease_cleveland.csv', 14);

        X = rawData(:, 1:13);   % 13 input features
        y = rawData(:, 14);     % original label is 0,1,2,3,4 (severity)

        y = double(y > 0);

        for c = 1:13
            thisColumn = X(:, c);
            missingSpots = isnan(thisColumn);
            if sum(missingSpots) > 0
                thisColumn(missingSpots) = median(thisColumn(~missingSpots));
                X(:, c) = thisColumn;
            end
        end
    end

    X = X';
    y = y';

    fprintf('Total samples in this dataset: %d\n', size(X, 2));

    positiveIdx = find(y == 1);
    negativeIdx = find(y == 0);
    positiveIdx = positiveIdx(randperm(length(positiveIdx)));
    negativeIdx = negativeIdx(randperm(length(negativeIdx)));

    numTestPositive = round(testFraction * length(positiveIdx));
    numTestNegative = round(testFraction * length(negativeIdx));

    testIdx     = [positiveIdx(1:numTestPositive), negativeIdx(1:numTestNegative)];
    trainPoolIdx = [positiveIdx(numTestPositive+1:end), negativeIdx(numTestNegative+1:end)];

    Xtest = X(:, testIdx);
    ytest = y(testIdx);
    Xpool = X(:, trainPoolIdx);   % the "pool" we draw our small
    ypool = y(trainPoolIdx);      % training subsets from

    fprintf('Training pool size: %d | Test set size: %d\n', ...
        length(ypool), length(ytest));

    for s = 1:length(sampleSizes)

        n = sampleSizes(s);

        if n == -1
            % special case: use the WHOLE training pool
            chosenIdx = 1:length(ypool);
            nLabel = 'full';
        else
            n = min(n, length(ypool));   % just in case n is too big

            poolPos = find(ypool == 1); poolPos = poolPos(randperm(length(poolPos)));
            poolNeg = find(ypool == 0); poolNeg = poolNeg(randperm(length(poolNeg)));

            numPos = round(n * sum(ypool==1) / length(ypool));
            numNeg = n - numPos;
            numPos = min(numPos, length(poolPos));
            numNeg = min(numNeg, length(poolNeg));

            chosenIdx = [poolPos(1:max(numPos,1)), poolNeg(1:max(numNeg,1))];
            nLabel = num2str(n);
        end

        Xtrain = Xpool(:, chosenIdx);
        ytrain = ypool(chosenIdx);

        trainMean = mean(Xtrain, 2);
        trainStd  = std(Xtrain, 0, 2);
        trainStd(trainStd == 0) = 1;   % avoid dividing by zero

        XtrainNorm = (Xtrain - trainMean) ./ trainStd;
        XtestNorm  = (Xtest  - trainMean) ./ trainStd;

        fprintf('\n  --- n = %s (actual size = %d) ---\n', nLabel, length(ytrain));

        %% Method 1: No regularization
        [acc1, auc1, var1, ~] = trainAndTestCommittee( ...
            XtrainNorm, ytrain, XtestNorm, ytest, ...
            numNetworks, hiddenUnits, maxEpochs, 'none', 0);

        %% Method 2: Fixed weight decay
        bestLambda = chooseLambdaByCrossValidation( ...
            XtrainNorm, ytrain, hiddenUnits, maxEpochs, lambdaChoices);

        [acc2, auc2, var2, ~] = trainAndTestCommittee( ...
            XtrainNorm, ytrain, XtestNorm, ytest, ...
            numNetworks, hiddenUnits, maxEpochs, 'fixed', bestLambda);

        %% Method 3: Bayesian regularization
        [acc3, auc3, var3, gamma3] = trainAndTestCommittee( ...
            XtrainNorm, ytrain, XtestNorm, ytest, ...
            numNetworks, hiddenUnits, maxEpochs, 'bayes', 0);

        fprintf('    No regularization : acc=%.3f  auc=%.3f  variance=%.4f\n', acc1, auc1, var1);
        fprintf('    Fixed decay (L=%.3g): acc=%.3f  auc=%.3f  variance=%.4f\n', bestLambda, acc2, auc2, var2);
        fprintf('    Bayesian reg.      : acc=%.3f  auc=%.3f  variance=%.4f  gamma=%.2f\n', acc3, auc3, var3, gamma3);

        % save these 3 results as new rows in our results table
        allResults(end+1, :) = {datasetNames{datasetNumber}, nLabel, length(ytrain), 'No Reg',      acc1, auc1, var1, NaN}; %#ok<SAGROW>
        allResults(end+1, :) = {datasetNames{datasetNumber}, nLabel, length(ytrain), 'Fixed Decay', acc2, auc2, var2, NaN}; %#ok<SAGROW>
        allResults(end+1, :) = {datasetNames{datasetNumber}, nLabel, length(ytrain), 'Bayesian',    acc3, auc3, var3, gamma3}; %#ok<SAGROW>

    end
end

columnNames = {'Dataset', 'n', 'n_actual', 'Method', 'Accuracy', 'AUC', 'Variance', 'Gamma'};

fprintf('\n%-8s %-6s %-8s %-14s %-8s %-8s %-10s %-8s\n', columnNames{:});
for r = 1:size(allResults, 1)
    fprintf('%-8s %-6s %-8d %-14s %-8.3f %-8.3f %-10.4f %-8.2f\n', allResults{r,:});
end

fileID = fopen('results/results_table.csv', 'w');
fprintf(fileID, '%s,%s,%s,%s,%s,%s,%s,%s\n', columnNames{:});
for r = 1:size(allResults, 1)
    fprintf(fileID, '%s,%s,%d,%s,%.6f,%.6f,%.6f,%.6f\n', allResults{r,:});
end
fclose(fileID);

makeResultPlots(allResults, datasetNames);

fprintf('\nAll done! Check the "results" folder for the table and plots.\n');

end

%  helper function

function net = trainOneNetwork(X, y, numHidden, mode, lambda, maxEpochs)

    [numInputs, numSamples] = size(X);
    numOutputs = 1;   % we only have one output neuron (yes/no diabetes etc.)

    W1 = rand(numHidden, numInputs) * 2 - 1;
    b1 = rand(numHidden, 1) * 2 - 1;
    W2 = rand(numOutputs, numHidden) * 2 - 1;
    b2 = rand(numOutputs, 1) * 2 - 1;

    weightVector = packWeights(W1, b1, W2, b2);
    numWeights = length(weightVector);

    mu = 0.001;
    muIncreaseFactor = 10;
    muDecreaseFactor = 0.1;
    muMax = 1e10;

    if strcmp(mode, 'fixed')
        alpha = lambda;
    elseif strcmp(mode, 'bayes')
        alpha = 0.01;
    else
        alpha = 0;   % mode = 'none' means no penalty at all
    end
    beta = 1;

    % Compute the network's current error before we've trained at all
    [~, output] = forwardPass(X, W1, b1, W2, b2);
    error = y - output;
    sumSquaredError = sum(error.^2);

    if strcmp(mode, 'bayes') || strcmp(mode, 'fixed')
        cost = beta * sumSquaredError + alpha * sum(weightVector.^2);
    else
        cost = sumSquaredError;
    end

    for epoch = 1:maxEpochs

        J = computeJacobian(X, W1, b1, W2, b2);
        JtJ = J' * J;                 % approximates the "curvature" of the error surface
        gradientHalf = J' * error';   % related to the gradient (direction of steepest increase)

        if strcmp(mode, 'bayes') || strcmp(mode, 'fixed')
            stepDirection = beta * gradientHalf + alpha * weightVector;
            curvatureApprox = beta * JtJ;
        else
            stepDirection = gradientHalf;
            curvatureApprox = JtJ;
        end

        if norm(stepDirection) < 1e-7
            break
        end

        stepWorked = false;
        attempt = 0;

        while ~stepWorked && attempt < 20

            if strcmp(mode, 'bayes') || strcmp(mode, 'fixed')
                weightChange = -(curvatureApprox + (alpha + mu) * eye(numWeights)) \ stepDirection;
            else
                weightChange = -(curvatureApprox + mu * eye(numWeights)) \ stepDirection;
            end

            newWeightVector = weightVector + weightChange;
            [W1new, b1new, W2new, b2new] = unpackWeights(newWeightVector, numInputs, numHidden, numOutputs);

            [~, newOutput] = forwardPass(X, W1new, b1new, W2new, b2new);
            newError = y - newOutput;
            newSumSquaredError = sum(newError.^2);

            if strcmp(mode, 'bayes') || strcmp(mode, 'fixed')
                newCost = beta * newSumSquaredError + alpha * sum(newWeightVector.^2);
            else
                newCost = newSumSquaredError;
            end

            if newCost < cost
                stepWorked = true;
                weightVector = newWeightVector;
                W1 = W1new; b1 = b1new; W2 = W2new; b2 = b2new;
                error = newError;
                sumSquaredError = newSumSquaredError;
                cost = newCost;
                mu = mu * muDecreaseFactor;
            else
                mu = mu * muIncreaseFactor;
                if mu > muMax
                    break
                end
            end
            attempt = attempt + 1;
        end

        if mu > muMax
            break
        end

        if strcmp(mode, 'bayes')

            curvatureForGamma = beta * JtJ + alpha * eye(numWeights);
            inverseMatrix = inv(curvatureForGamma + 1e-10 * eye(numWeights)); %#ok<MINV>
            gamma = numWeights - alpha * trace(inverseMatrix);
            gamma = max(0.1, min(numWeights - 0.1, gamma));

            alpha = gamma / (2 * sum(weightVector.^2) + eps);
            newBeta = (numSamples - gamma) / (2 * sumSquaredError + eps);
            newBeta = min(newBeta, 1e8);   % also cap beta so it can't blow up
            if newBeta > 0
                beta = newBeta;
            end

            cost = beta * sumSquaredError + alpha * sum(weightVector.^2);
        end

    end

    % Package up the final trained network to return
    net.W1 = W1;
    net.b1 = b1;
    net.W2 = W2;
    net.b2 = b2;
    net.mode = mode;

    if strcmp(mode, 'bayes')
        net.alpha = alpha;
        net.beta = beta;
        J = computeJacobian(X, W1, b1, W2, b2);
        finalCurvature = beta * (J' * J) + alpha * eye(numWeights);
        finalInverse = inv(finalCurvature + 1e-10 * eye(numWeights)); %#ok<MINV>
        net.gamma = numWeights - alpha * trace(finalInverse);
    else
        net.gamma = NaN;   % gamma only makes sense for Bayesian regularization
    end

end


function [hiddenOutput, finalOutput] = forwardPass(X, W1, b1, W2, b2)

    hiddenInput  = W1 * X + b1;
    hiddenOutput = tanSigmoid(hiddenInput);

    finalInput  = W2 * hiddenOutput + b2;
    finalOutput = logSigmoid(finalInput);

end


function J = computeJacobian(X, W1, b1, W2, b2)

    [numInputs, numSamples] = size(X);
    numHidden = size(W1, 1);

    [hiddenOutput, finalOutput] = forwardPass(X, W1, b1, W2, b2);

    % derivative of the logsig activation function: logsig'(x) = a*(1-a)
    dOutput = finalOutput .* (1 - finalOutput);
    % derivative of the tansig activation function: tansig'(x) = 1 - a^2
    dHidden = 1 - hiddenOutput.^2;

    numWeights = numHidden*numInputs + numHidden + numHidden*1 + 1;
    J = zeros(numSamples, numWeights);

    % Loop over every training sample one at a time and work out that
    % sample's row of the Jacobian.
    for sampleIdx = 1:numSamples

        outputSensitivity = -dOutput(sampleIdx);

        % backpropagate that sensitivity back to the hidden layer
        hiddenSensitivity = dHidden(:, sampleIdx) .* (W2' * outputSensitivity);

        % now work out how much each individual weight contributed
        dW2 = outputSensitivity * hiddenOutput(:, sampleIdx)';
        db2 = outputSensitivity;
        dW1 = hiddenSensitivity * X(:, sampleIdx)';
        db1 = hiddenSensitivity;

        % flatten everything into one row and store it
        J(sampleIdx, :) = [dW1(:); db1(:); dW2(:); db2(:)]';
    end

end


function weightVector = packWeights(W1, b1, W2, b2)
    weightVector = [W1(:); b1(:); W2(:); b2(:)];
end


function [W1, b1, W2, b2] = unpackWeights(weightVector, numInputs, numHidden, numOutputs)

    i1 = numHidden * numInputs;
    W1 = reshape(weightVector(1:i1), numHidden, numInputs);

    i2 = i1 + numHidden;
    b1 = weightVector(i1+1 : i2);

    i3 = i2 + numOutputs*numHidden;
    W2 = reshape(weightVector(i2+1 : i3), numOutputs, numHidden);

    b2 = weightVector(i3+1 : i3+numOutputs);
end


function y = tanSigmoid(n)
    y = 2 ./ (1 + exp(-2*n)) - 1;
end


function y = logSigmoid(n)
    y = 1 ./ (1 + exp(-n));
end


function [hiddenOutput, finalOutput] = runTrainedNetwork(net, X)
    [hiddenOutput, finalOutput] = forwardPass(X, net.W1, net.b1, net.W2, net.b2);
end


function [accuracy, aucValue, predictionVariance, averageGamma] = ...
    trainAndTestCommittee(Xtrain, ytrain, Xtest, ytest, numNetworks, numHidden, maxEpochs, mode, lambda)

    allPredictions = zeros(numNetworks, length(ytest));
    gammaValues = [];

    for i = 1:numNetworks
        net = trainOneNetwork(Xtrain, ytrain, numHidden, mode, lambda, maxEpochs);

        [~, predictions] = runTrainedNetwork(net, Xtest);
        allPredictions(i, :) = predictions;

        if strcmp(mode, 'bayes')
            gammaValues = [gammaValues, net.gamma];
        end
    end

    % combine the committee's predictions by simple averaging
    averagedPrediction = mean(allPredictions, 1);
    predictedLabels = averagedPrediction >= 0.5;

    accuracy = mean(predictedLabels == ytest);
    aucValue = computeAUC(ytest, averagedPrediction);

    predictionVariance = mean(var(allPredictions, 0, 1));

    if isempty(gammaValues)
        averageGamma = NaN;
    else
        averageGamma = mean(gammaValues);
    end

end


function bestLambda = chooseLambdaByCrossValidation(Xtrain, ytrain, numHidden, maxEpochs, lambdaChoices)

    K = 5;
    % if we don't have enough samples of each class for 5 folds,
    % use fewer folds instead
    if min(sum(ytrain==0), sum(ytrain==1)) < K
        K = max(min(sum(ytrain==0), sum(ytrain==1)), 2);
    end

    numSamples = length(ytrain);
    foldAssignment = mod(randperm(numSamples), K) + 1;

    averageErrorPerLambda = zeros(1, length(lambdaChoices));

    for li = 1:length(lambdaChoices)
        thisLambda = lambdaChoices(li);
        errorPerFold = zeros(1, K);

        for k = 1:K
            validationMask = (foldAssignment == k);
            trainMask = ~validationMask;

            if sum(trainMask) < 4
                errorPerFold(k) = NaN;
                continue
            end

            net = trainOneNetwork(Xtrain(:, trainMask), ytrain(trainMask), ...
                numHidden, 'fixed', thisLambda, maxEpochs);

            [~, prediction] = runTrainedNetwork(net, Xtrain(:, validationMask));
            predictedLabel = prediction >= 0.5;
            errorPerFold(k) = mean(predictedLabel ~= ytrain(validationMask));
        end

        validFolds = ~isnan(errorPerFold);
        averageErrorPerLambda(li) = mean(errorPerFold(validFolds));
    end

    [~, bestIndex] = min(averageErrorPerLambda);
    bestLambda = lambdaChoices(bestIndex);

end


function aucValue = computeAUC(trueLabels, predictedScores)

    positiveScores = predictedScores(trueLabels == 1);
    negativeScores = predictedScores(trueLabels == 0);

    if isempty(positiveScores) || isempty(negativeScores)
        aucValue = NaN;
        return
    end

    allScores = [positiveScores(:); negativeScores(:)];
    [~, ~, ranks] = unique(allScores);
    ranks = double(ranks);

    % if two scores are tied, give them both the average of the ranks
    % they would have taken up
    for v = unique(ranks)'
        tiedSpots = (ranks == v);
        if sum(tiedSpots) > 1
            ranks(tiedSpots) = mean(find(tiedSpots));
        end
    end

    numPositive = length(positiveScores);
    numNegative = length(negativeScores);

    rankSumOfPositives = sum(ranks(1:numPositive));
    U = rankSumOfPositives - numPositive*(numPositive+1)/2;
    aucValue = U / (numPositive * numNegative);

end


function data = readDataFile(filename, numColumns)

    fileID = fopen(filename, 'r');
    if fileID == -1
        error('Could not open file: %s', filename);
    end

    rawLines = textscan(fileID, '%s', 'Delimiter', '\n');
    fclose(fileID);
    lines = rawLines{1};

    numRows = length(lines);
    data = nan(numRows, numColumns);

    for i = 1:numRows
        pieces = strsplit(lines{i}, ',');
        for j = 1:numColumns
            value = strtrim(pieces{j});
            if strcmp(value, '?') || isempty(value)
                data(i, j) = NaN;
            else
                data(i, j) = str2double(value);
            end
        end
    end

end


function makeResultPlots(allResults, datasetNames)

    nLabels = {'50', '100', '200', 'full'};
    methodNames = {'No Reg', 'Fixed Decay', 'Bayesian'};
    lineColors = {[0.85 0.33 0.10], [0.49 0.18 0.56], [0.00 0.45 0.74]};

    figure('Position', [100 100 1000 400]);

    for d = 1:length(datasetNames)
        subplot(1, 2, d);
        hold on;
        grid on;

        for m = 1:3
            yValues = nan(1, 4);
            for k = 1:4
                acc = lookupValue(allResults, datasetNames{d}, nLabels{k}, methodNames{m}, 5);
                yValues(k) = acc;
            end
            plot(1:4, yValues, '-o', 'Color', lineColors{m}, ...
                'LineWidth', 2, 'MarkerFaceColor', lineColors{m});
        end

        set(gca, 'XTick', 1:4, 'XTickLabel', nLabels);
        xlabel('Training set size (n)');
        ylabel('Accuracy');
        title(datasetNames{d});
        if d == 1
            legend(methodNames, 'Location', 'southeast');
        end
        ylim([0.4 1]);
    end

    saveas(gcf, 'results/fig_accuracy_vs_n.png');

    figure('Position', [100 100 600 400]);
    hold on;
    grid on;

    datasetColors = {[0.00 0.45 0.74], [0.85 0.33 0.10]};

    for d = 1:length(datasetNames)
        yValues = nan(1, 4);
        for k = 1:4
            gammaVal = lookupValue(allResults, datasetNames{d}, nLabels{k}, 'Bayesian', 8);
            yValues(k) = gammaVal;
        end
        plot(1:4, yValues, '-s', 'Color', datasetColors{d}, ...
            'LineWidth', 2, 'MarkerFaceColor', datasetColors{d});
    end

    set(gca, 'XTick', 1:4, 'XTickLabel', nLabels);
    xlabel('Training set size (n)');
    ylabel('Effective number of parameters (gamma)');
    title('Effective parameters vs n (Bayesian regularization only)');
    legend(datasetNames, 'Location', 'southeast');

    saveas(gcf, 'results/fig_effective_params_vs_n.png');

end


function value = lookupValue(allResults, datasetName, nLabel, methodName, columnNumber)

    value = NaN;
    for r = 1:size(allResults, 1)
        if strcmp(allResults{r,1}, datasetName) && ...
           strcmp(allResults{r,2}, nLabel) && ...
           strcmp(allResults{r,4}, methodName)
            value = allResults{r, columnNumber};
            return
        end
    end
end