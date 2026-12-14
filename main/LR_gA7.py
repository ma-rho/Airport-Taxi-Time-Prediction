"""EMS740 Group A7: polynomial linear regression on PCA-reduced aircraft data.
"""

#import the libraries needed for the program
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') #save graphs as images without opening a window
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline #import machine learning tools
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import ttest_rel
from joblib import dump


#sets up the main folder and results folder
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'lr_results'
OUT.mkdir(exist_ok=True)
FEATURES = [f'PC{i}' for i in range(1, 6)] #define the input features and target variable
TARGET = 'taxi_time'
CANDIDATE_DEGREES = (1, 2, 3) #polynomial degrees to compare

#load a dataset and check for missing or invalid values
def read_split(name):
    df = pd.read_csv(ROOT / f'{name}_reduced_gA7.csv')    
    missing = set(FEATURES + [TARGET]) - set(df.columns) #check that all required columns exist
    if missing:
        raise ValueError(f'{name} missing columns: {sorted(missing)}')
    values = df[FEATURES + [TARGET]].to_numpy(dtype=float) #this checks for missing or infinite numerical values
    if not np.isfinite(values).all():
        raise ValueError(f'Non-finite values in {name} data')
    return df[FEATURES].to_numpy(float), df[TARGET].to_numpy(float) #return input features and actual taxi times


#this calculates the model's prediction accuracy
def metrics(y, pred):
    nz = y != 0
    return {    
        'RMSE': float(np.sqrt(mean_squared_error(y, pred))), #this is the Root Mean Squared Error 
        'MAE': float(mean_absolute_error(y, pred)), # MAE = Mean Absolute Error
        'R2': float(r2_score(y, pred)), # R2 = R-squared score        
        'MRE_percent': float( # MRE = Mean Relative Error as a percentage
            np.mean(np.abs((y[nz] - pred[nz]) / y[nz])) * 100
        ) if nz.any() else np.nan,
    }

#saves actual and predicted taxi times into a CSV file
def save_split(name, y, pred):
    df = pd.DataFrame({
        'Actual_Taxi_Time': y,
        'Predicted_Taxi_Time': pred,
        'Error': pred - y,
        'Absolute_Error': np.abs(pred - y)
    })

    df.to_csv(
        OUT / f'lr_{name.lower()}_predictions.csv',
        index=False
    )



def plot_test(y, pred): #this will create graphs to show the models performance
    lo = float(min(np.min(y), np.min(pred)))#this will find the minimum and maximum values for the graph
    hi = float(max(np.max(y), np.max(pred)))    
    plt.figure(figsize=(7, 6)) #Graph 1: Actual taxi time compared with predicted taxi time
    plt.scatter(y, pred, s=18, alpha=.55)
    plt.plot([lo, hi], [lo, hi], 'k--', #the dashed lines represent perfect predictions
             label='Perfect prediction')
    plt.xlabel('Actual taxi time (minutes)')
    plt.ylabel('Predicted taxi time (minutes)')
    plt.title('Polynomial LR: Actual vs predicted (test)')
    plt.legend()
    plt.tight_layout()
    plt.savefig( #saves the graph
        OUT / 'lr_actual_vs_predicted.png',
        dpi=200
    )
    plt.close()
    plt.figure(figsize=(7, 5)) #Graph 2: Residual errors
    plt.scatter(pred, y - pred, s=18, alpha=.55)
    plt.axhline(0, color='black', linestyle='--') #zero line indicates no prediction error
    plt.xlabel('Predicted taxi time (minutes)')
    plt.ylabel('Residual: actual - predicted (minutes)')
    plt.title('Polynomial LR: Test residuals')
    
    plt.tight_layout()
    plt.savefig( #save the original residual graph
        OUT / 'lr_test_residuals.png',
        dpi=200
    )
    plt.ylim(-50, 50) #zoom into residual errors
    plt.savefig( #save the zoomed-in graph
        OUT / 'lr_test_residuals_zoomed.png',
        dpi=200
    )
    plt.close()


#this calculates a confidence interval for improvement over a baseline
def bootstrap_improvement_ci(y, pred, baseline, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed) #set random seed for consistent results
    improvement = np.abs(y - baseline) - np.abs(y - pred) #compares the baseline errors against the model errors
    samples = rng.integers( #generates random samples from the test data
        0, len(y), (n_boot, len(y))
    )
    estimates = improvement[samples].mean(axis=1) #calculates the average improvement for each sample
    return np.quantile(estimates, [0.025, 0.975]) #this will return the 95% confidence interval


#main program
def main():
    X_train, y_train = read_split('train') #this will load the training, validation and testing datasets
    X_val, y_val = read_split('validation')
    X_test, y_test = read_split('test')
    print( #displays the number of records in each dataset
        f'Rows: training={len(y_train)}, '
        f'validation={len(y_val)}, test={len(y_test)}'
    )

    candidates = []

   
    for degree in CANDIDATE_DEGREES:  #test different polynomial degrees
        model = Pipeline([ #Creation of the Linear Regression model
            
            ('scaler', StandardScaler()), #standardise's the input features
            ('polynomial', PolynomialFeatures( #addition of polynomial features
                degree=degree,
                include_bias=False
            )), 
            ('regression', LinearRegression()), #apply LR
        ])
        
        model.fit(X_train, y_train) #train the model by using the training dataset
        result = metrics(y_val, model.predict(X_val)) #test the model on the validation dataset

        
        candidates.append({ #stores the results for each polynomial degree
            'Degree': degree,
            'Num_Polynomial_Features':
                model.named_steps['polynomial'].n_output_features_,
            'Validation_RMSE': result['RMSE'],
            'Validation_MAE': result['MAE'],
            'Validation_R2': result['R2'],
            'model': model
        })
    
    summary = pd.DataFrame([ #creates a table comparing the polynomial degrees
        {k: v for k, v in c.items() if k != 'model'}
        for c in candidates
    ])
    summary.to_csv( #save the validation results
        OUT / 'lr_degree_validation.csv',
        index=False
    )

    print('\nValidation comparison:')
    print(summary.to_string(index=False))
    best = min( #this will select the model with the lowest validation RMSE
        candidates,
        key=lambda r: r['Validation_RMSE']
    )
    model = best['model']
    print(
        f'\nSelected polynomial degree '
        f'(validation RMSE): {best["Degree"]}'
    )
    dump(model, OUT / 'lr_model_gA7.joblib') #saves the trained Linear Regression model

    rows = []

    for name, X, y in [ #evaluate the model using all three datasets
        ('train', X_train, y_train),
        ('validation', X_val, y_val),
        ('test', X_test, y_test)
    ]:
        
        pred = model.predict(X) #this predicts taxi times
        save_split(name, y, pred) #save actual and predicted values
        rows.append({ #this will calculates and store the performance metrics
            'Dataset': name.capitalize(),
            **metrics(y, pred)
        })
        
        if name == 'test': #this will carry out additional testing using the test dataset
            plot_test(y, pred) #this will generate the prediction and residual graphs            
            baseline = np.full_like( #this will create a baseline using the average training taxi time
                y,
                np.mean(y_train),
                dtype=float
            )
            ci = bootstrap_improvement_ci( #calculate confidence intervals
                y, pred, baseline
            )
            
            test_result = ttest_rel( #compare the model errors with baseline errors
                np.abs(y - baseline),
                np.abs(y - pred)
            )
            stats = pd.DataFrame([{ #stores the statistical test results
                'Test': 'Paired t-test on absolute errors vs train-mean baseline',
                't_statistic': test_result.statistic,
                'p_value_two_sided': test_result.pvalue,
                'MAE_Improvement_Minutes':
                    np.mean(
                        np.abs(y - baseline) -
                        np.abs(y - pred)
                    ),
                'Bootstrap_95CI_Lower': ci[0],
                'Bootstrap_95CI_Upper': ci[1]
            }])
            stats.to_csv( #saves statistical results
                OUT / 'lr_statistical_test.csv',
                index=False
            )
            print('\nPaired baseline comparison (interpret assumptions and effect size):')
            print(stats.to_string(index=False))

    
    report = pd.DataFrame(rows) #creates the final performance results table
    report.to_csv( #saves RMSE, MAE, R2 and MRE results
        OUT / 'lr_metrics.csv',
        index=False
    )
    print('\nDataset metrics:')
    print(report.to_string(index=False))
    print(f'\nOutputs saved in: {OUT}') #shows where all results have been saved



if __name__ == '__main__': #run the program
    main()
