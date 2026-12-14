%% EMS740 Group A7 - ANFIS taxi-time prediction
% Requires MATLAB + Fuzzy Logic Toolbox (recent release with genfis,
% genfisOptions, anfisOptions, anfis and evalfis).
% Run ANFIS_gA7 from the folder containing the three CSV files.
% Initial fuzzy models are built with subtractive clustering.
% Radius is compared using VALIDATION ONLY; TEST is evaluated once.

clear; clc; close all;
scriptDir = fileparts(mfilename('fullpath'));
if isempty(scriptDir), scriptDir = pwd; end
outputDir = fullfile(scriptDir, 'anfis_results');
if ~exist(outputDir, 'dir'), mkdir(outputDir); end

featureNames = {'PC1','PC2','PC3','PC4','PC5'};
trainTable = readtable(fullfile(scriptDir,'train_reduced_gA7.csv'));
valTable   = readtable(fullfile(scriptDir,'validation_reduced_gA7.csv'));
testTable  = readtable(fullfile(scriptDir,'test_reduced_gA7.csv'));

Xtrain = trainTable{:, featureNames};  ytrain = trainTable.taxi_time;
Xval   = valTable{:, featureNames};    yval   = valTable.taxi_time;
Xtest  = testTable{:, featureNames};   ytest  = testTable.taxi_time;

if any(~isfinite([Xtrain(:);Xval(:);Xtest(:);ytrain(:);yval(:);ytest(:)]))
    error('Missing or infinite values in input data');
end
fprintf('Rows: training=%d, validation=%d, test=%d\n',numel(ytrain),numel(yval),numel(ytest));

%% Standardisation: use training mean and standard deviation only
mu = mean(Xtrain,1);
sigma = std(Xtrain,0,1);
sigma(sigma == 0) = 1;
Xtrain = (Xtrain - mu)./sigma;
Xval = (Xval - mu)./sigma;
Xtest = (Xtest - mu)./sigma;

%% Candidate clustering radii (research/justify choices in report)
radii = [0.4 0.6 0.8];
epochs = 50;
maxRules = 50; % limit to avoid impractical rule explosion
validationRows = [];
bestRMSE = inf;
bestFis = [];
bestRadius = NaN;
bestTrainError = [];
bestCheckError = [];

for i = 1:numel(radii)
    radius = radii(i);
    fprintf('\nTrying subtractive clustering radius %.2f...\n',radius);
    try
        genOpts = genfisOptions('SubtractiveClustering');
        genOpts.ClusterInfluenceRange = radius;
        initialFis = genfis(Xtrain, ytrain, genOpts);
        numberRules = numel(initialFis.Rules);
        if numberRules > maxRules
            fprintf('Skipping %d rules (maxRules=%d)\n',numberRules,maxRules);
            validationRows = [validationRows; radius,numberRules,NaN,NaN]; %#ok<AGROW>
            continue;
        end
        opts = anfisOptions('InitialFIS', initialFis, 'EpochNumber',epochs);
        opts.ValidationData = [Xval yval];
        opts.DisplayANFISInformation = 0;
        opts.DisplayErrorValues = 0;
        opts.DisplayStepSize = 0;
        opts.DisplayFinalResults = 0;
        % ANFIS uses hybrid learning by default for this toolbox workflow.
        [trainedFis, trainError, ~, checkFis, checkError] = anfis([Xtrain ytrain],opts);
        % Keep the validation-best checkpoint when MATLAB provides it.
        candidateFis = trainedFis;
        if ~isempty(checkFis), candidateFis = checkFis; end
        predVal = evalfis(candidateFis,Xval);
        rmseVal = sqrt(mean((yval-predVal).^2));
        maeVal = mean(abs(yval-predVal));
        validationRows = [validationRows; radius,numberRules,rmseVal,maeVal]; %#ok<AGROW>
        fprintf('Rules=%d, validation RMSE=%.3f min, MAE=%.3f min\n',numberRules,rmseVal,maeVal);
        if rmseVal < bestRMSE
            bestRMSE = rmseVal;
            bestFis = candidateFis;
            bestRadius = radius;
            bestTrainError = trainError;
            bestCheckError = checkError;
        end
    catch ME
        warning('Radius %.2f failed: %s',radius,ME.message);
        validationRows = [validationRows; radius,NaN,NaN,NaN]; %#ok<AGROW>
    end
end

validationSummary = array2table(validationRows, ...
    'VariableNames',{'ClusterRadius','Rules','Validation_RMSE','Validation_MAE'});
writetable(validationSummary,fullfile(outputDir,'anfis_radius_validation.csv'));
disp(validationSummary);
if isempty(bestFis)
    error(['No candidate ANFIS model completed. Check MATLAB Fuzzy Logic Toolbox ' ...
        'compatibility, maxRules, or clustering settings.']);
end
fprintf('\nSelected radius on validation RMSE: %.2f\n',bestRadius);
save(fullfile(outputDir,'anfis_model_gA7.mat'), 'bestFis','bestRadius','mu','sigma','featureNames');

%% Metrics and predictions - TEST is only used after model selection
splitNames = {'train','validation','test'};
allX = {Xtrain,Xval,Xtest};
allY = {ytrain,yval,ytest};
metricMatrix = zeros(3,4);
for k = 1:3
    y = allY{k};
    predicted = evalfis(bestFis,allX{k});
    err = predicted-y;
    metricMatrix(k,1) = sqrt(mean(err.^2)); % RMSE
    metricMatrix(k,2) = mean(abs(err)); % MAE
    metricMatrix(k,3) = 1 - sum(err.^2)/sum((y-mean(y)).^2); % R^2
    positive = y ~= 0;
    if any(positive)
        metricMatrix(k,4) = mean(abs(err(positive)./y(positive)))*100; % MRE (%)
    else
        metricMatrix(k,4) = NaN;
    end
    predictionsTable = table(y,predicted,err,abs(err), ...
        'VariableNames',{'Actual_Taxi_Time','Predicted_Taxi_Time','Error','Absolute_Error'});
    writetable(predictionsTable,fullfile(outputDir,sprintf('anfis_%s_predictions.csv',splitNames{k})));
end
metrics = array2table(metricMatrix,'VariableNames',{'RMSE','MAE','R2','MRE_percent'});
metrics.Dataset = string(splitNames(:));
metrics = movevars(metrics,'Dataset','Before',1);
writetable(metrics,fullfile(outputDir,'anfis_metrics.csv'));
disp(metrics);

%% Test figures
predTest = evalfis(bestFis,Xtest);
fig = figure('Visible','off');
scatter(ytest,predTest,14,'filled'); hold on;
bounds = [min([ytest;predTest]),max([ytest;predTest])];
plot(bounds,bounds,'k--','LineWidth',1.5); grid on;
xlabel('Actual taxi time (minutes)'); ylabel('Predicted taxi time (minutes)');
title('ANFIS: Actual vs predicted (test)');
saveas(fig,fullfile(outputDir,'anfis_actual_vs_predicted.png')); close(fig);
fig = figure('Visible','off');
scatter(predTest,ytest-predTest,14,'filled'); hold on;
yline(0,'k--'); grid on;
xlabel('Predicted taxi time (minutes)'); ylabel('Residual: actual - predicted (minutes)');
title('ANFIS: Test residuals');
saveas(fig,fullfile(outputDir,'anfis_test_residuals.png')); close(fig);
fig = figure('Visible','off');
plot(bestTrainError,'LineWidth',1.5); hold on;
if ~isempty(bestCheckError), plot(bestCheckError,'LineWidth',1.5); end
grid on; xlabel('Training epoch'); ylabel('Error');
title('ANFIS training and validation error');
if isempty(bestCheckError), legend('Training'); else, legend('Training','Validation'); end
saveas(fig,fullfile(outputDir,'anfis_learning_curve.png')); close(fig);

%% Paired test against a training-mean baseline, and paired bootstrap CI
baseline = mean(ytrain)*ones(size(ytest));
difference = abs(ytest-baseline)-abs(ytest-predTest);
rng(42); bootMeans = zeros(2000,1);
for b = 1:numel(bootMeans)
    idx = randi(numel(ytest),numel(ytest),1);
    bootMeans(b) = mean(difference(idx));
end
boundsCI = prctile(bootMeans,[2.5 97.5]);
% Standard two-sided paired t-test requires Statistics and Machine Learning Toolbox.
try
    [~,p,~,stats] = ttest(abs(ytest-baseline),abs(ytest-predTest));
    tValue = stats.tstat;
catch
    p = NaN; tValue = NaN;
    warning('ttest unavailable: bootstrap CI was still computed.');
end
statResults = table(tValue,p,mean(difference),boundsCI(1),boundsCI(2), ...
    'VariableNames',{'t_statistic','p_value_two_sided','MAE_Improvement_Minutes', ...
    'Bootstrap_95CI_Lower','Bootstrap_95CI_Upper'});
writetable(statResults,fullfile(outputDir,'anfis_statistical_test.csv'));
disp(statResults);
fprintf('\nANFIS outputs saved in: %s\n',outputDir);
