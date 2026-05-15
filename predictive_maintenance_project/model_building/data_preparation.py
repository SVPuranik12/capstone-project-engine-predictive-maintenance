
# 1. Import necessary libraries for data manipulation
import pandas as pd
import sklearn
import os # for creating a folder
import numpy as np
from sklearn.model_selection import train_test_split # for data preprocessing and pipeline creation
from huggingface_hub import login, HfApi # for hugging face space authentication to upload files

#2. Authentication Using API token
api = HfApi(token=os.getenv("HF_TOKEN"))

#3. Dataset loading from HF
DATASET_PATH = "hf://datasets/svpuranik/predictive-maintenance-project-data-deployment/engine_data.csv"

df_main_data = pd.read_csv(DATASET_PATH)

print("[Data Preparation] Dataset loaded successfully.")

# Creating the copy of main data set for further operations
df_engine_failure_modelling = df_main_data.copy()

# 4. Helper Functions
"""
brief:
    Compute box plot statistics (Q1, Q3, IQR, lower and upper whiskers) for one or multiple numerical features in a dataset.
Parameters:
    input_data_frame : The input dataframe containing the data.
    input_feature : feature for which statistics need to be computed.
    compute_for_all_features: If True, computes statistics for all numerical features in the dataframe else for a specifed feature.
Returns:
    A tuple containing box plot statistics values
"""
def get_box_plot_stats(input_data_frame, input_feature=None, compute_for_all_features=True):

    if compute_for_all_features:
        Q1 = input_data_frame.select_dtypes(exclude=["category"]).quantile(0.25)
        Q3 = input_data_frame.select_dtypes(exclude=["category"]).quantile(0.75)
    elif input_feature != "None":
        Q1 = input_data_frame[input_feature].quantile(0.25)
        Q3 = input_data_frame[input_feature].quantile(0.75)
    else:
        return 0


    IQR = Q3 - Q1  # Inter Quantile Range (75th perentile - 25th percentile)

    # Finding lower and upper bounds for all values. All values outside these bounds are outliers
    lower_whisker = (Q1 - 1.5 * IQR)
    upper_whisker = (Q3 + 1.5 * IQR)

    return Q1, Q3, IQR, lower_whisker, upper_whisker

"""
brief:
    Compute outlier-related statistics for all numerical features in a dataset using the Interquartile Range (IQR) method.
Parameters:
    input_data_frame : The input dataframe containing the data.
Returns:
    A dataframe containing outlier-related statistics
"""
def get_outlier_statistics(input_data_frame):

    Q1, Q3, IQR, lower_whisker, upper_whisker = get_box_plot_stats(input_data_frame, compute_for_all_features=True)

    df_q1 = Q1.to_frame(name='25th_Quantile')
    df_q3 = Q3.to_frame(name='75th_Quantile')
    iqr = pd.DataFrame(IQR, columns=['IQR'])
    lr = pd.DataFrame(lower_whisker, columns=['Lower_Whisker'])
    ur = pd.DataFrame(upper_whisker, columns=['Upper_Whisker'])

    quartile_ranges = pd.concat([df_q1, df_q3, iqr, lr, ur], axis=1)
    return quartile_ranges

"""
brief:
    Compute the count and percentage of outliers for each numerical feature in the dataset based on given lower and upper whisker thresholds.
Parameters:
    input_data_frame : The input dataframe containing the data.
    lower_whisker : Lower bound for outlier detection.
    upper_whisker : Upper bound for outlier detection.
Returns:
    A dataframe containing the count and percentage of outliers
"""
def get_outlier_count(input_data_frame=df_engine_failure_modelling, lower_whisker=0.0, upper_whisker=0.0):
    df_outlier_count = ((input_data_frame.select_dtypes(exclude=["category"]) < lower_whisker) | (input_data_frame.select_dtypes(exclude=["category"]) > upper_whisker)).sum()
    df_outlier_percent = ((input_data_frame.select_dtypes(exclude=["category"]) < lower_whisker) | (input_data_frame.select_dtypes(exclude=["category"]) > upper_whisker)).sum() / len(df_engine_failure_modelling) * 100

    outliers_count      = pd.DataFrame(df_outlier_count, columns=['Count'])
    outliers_percentage = pd.DataFrame(df_outlier_percent, columns=['% outliers'])

    outliers = pd.concat([outliers_count, outliers_percentage], axis=1)

    return outliers

"""
brief:
    Perform outlier treatment on a single numerical feature using the IQR method.
Parameters:
    input_data_frame : The input dataframe containing the data.
    predictor: numerical feature on which outlier treatment to be applied.
"""
def treat_outliers_for_given_predictor(input_data_frame, predictor):
    Q1, Q3, IQR, lower_whisker, upper_whisker = get_box_plot_stats(input_data_frame, predictor, compute_for_all_features=False)

    input_data_frame[predictor] = np.where(input_data_frame[predictor] > upper_whisker,
                                          upper_whisker,
                                          input_data_frame[predictor])

    input_data_frame[predictor] = np.where(input_data_frame[predictor] < lower_whisker,
                                           lower_whisker,
                                           input_data_frame[predictor])

# 5. Data cleaning

# 5A. Column name trasformation - Removes all spaces everywhere in the column names
df_engine_failure_modelling.columns = df_engine_failure_modelling.columns.str.replace(' ', '_')

# 5B. Feature Engineering
# 1. Fuel Pressure to Lubrication pressure ratio
df_engine_failure_modelling['Fuel_Lub_oil_pressure_ratio'] = np.round(df_engine_failure_modelling['Fuel_pressure']/df_engine_failure_modelling['Lub_oil_pressure'],
                                                                      decimals=3)

# 2. Fuel Pressure to coolant pressure ratio
df_engine_failure_modelling['Fuel_Coolant_pressure_ratio'] = np.round(df_engine_failure_modelling['Coolant_pressure']/df_engine_failure_modelling['Fuel_pressure'],
                                                                      decimals=3)

# 3. Temperature difference between Coolant and Lubrication oil
df_engine_failure_modelling['Effective_cooling_temperature'] = np.round(df_engine_failure_modelling['Coolant_temp'] - df_engine_failure_modelling['lub_oil_temp'],
                                                                      decimals=3)

# Binning Engine RPM

# Specifying bin labels
labels = [
    'Idle_mode',
    'Low_Speed_mode',
    'Normal_mode',
    'High_Load_mode',
    'Critical_mode'
]

# Creating categorical variable for RPM via binning
df_engine_failure_modelling['Engine_Mode_RPM'], rpm_bin_intervals = pd.cut(df_engine_failure_modelling['Engine_rpm'],
                                                                           bins=5,
                                                                           labels=labels,
                                                                           retbins=True)

# Specifying bin labels
labels = [
    'Low_coolant_temp',
    'Normal_coolant_temp',
    'High_coolant_temp'
]

# Specifying Bin values
bins = [df_engine_failure_modelling['Coolant_temp'].min() - 2 , 80, 105, df_engine_failure_modelling['Coolant_temp'].max() + 2]

# Creating categorical variable for coolant temperature via binning
df_engine_failure_modelling['Coolant_temp_bin'], coolant_temperature_bin_intervals = pd.cut(df_engine_failure_modelling['Coolant_temp'],
                                                         bins=bins,
                                                         labels=labels,
                                                         retbins=True)

# Specifying bin labels
labels = [
    'Low_lub_oil_temp',
    'Normal_lub_oil_temp',
    'High_lub_oil_temp'
]

# Specifying Bin values
df_engine_failure_modelling['lub_oil_temp_bin'], temperature_bin_intervals = pd.cut(df_engine_failure_modelling['lub_oil_temp'],
                                                                                    bins=3,
                                                                                    labels=labels,
                                                                                    retbins=True)

# 5C. Proper conversion of target variable
numeric_columns_as_category = "Engine_Condition"

# Appending the object type columns in main data frame
df_engine_failure_modelling[numeric_columns_as_category] = df_engine_failure_modelling[numeric_columns_as_category].astype('category')

# 5D. Drop duplicates
if (df_engine_failure_modelling.duplicated().sum() > 0):
    df_engine_failure_modelling.drop_duplicates(inplace=True)
    print("[Data Preparation] Dataset has {} duplicated values.".format(df_engine_failure_modelling.duplicated().sum()))
else:
    print("[Data Preparation] Dataset has no duplicate values.")

# 5E. Missing Entries check
if (df_engine_failure_modelling.isnull().sum().sum() > 0):
    print("[Data Preparation] Dataset has {} missing values.".format(df_engine_failure_modelling.isnull().sum().sum()))
else:
    print("[Data Preparation] Dataset has no missing values.")

# 5F. Outlier treatment
# treat coolant temp
outlier_field = 'Coolant_temp'
treat_outliers_for_given_predictor(input_data_frame=df_engine_failure_modelling, predictor=outlier_field)

Q1, Q3, IQR, lower_whisker, upper_whisker = get_box_plot_stats(df_engine_failure_modelling, compute_for_all_features=True)

outliers_post_treatment = get_outlier_count(df_engine_failure_modelling, lower_whisker, upper_whisker)

print(outliers_post_treatment)

print("[Data Preparation] Dataset cleaning and outlier treatment is successfully performed.")

# 6. Data Formulation

# Define the target variable for the classification task
target = 'Engine_Condition'

# List of numerical features in the dataset
numerical_features = ['Engine_rpm',
                      'Lub_oil_pressure',
                      'Fuel_pressure',
                      'Coolant_pressure',
                      'lub_oil_temp',
                      'Coolant_temp',
                      'Fuel_Lub_oil_pressure_ratio',
                      'Fuel_Coolant_pressure_ratio',
                      'Effective_cooling_temperature'
					 ]

# List of categorical features in the dataset
categorical_features = ['Engine_Mode_RPM',
                        'Coolant_temp_bin',
                        'lub_oil_temp_bin'
					  ]

# 7. Data Formulation as target and predictors

# Define predictor matrix (X) using selected numeric and categorical features
X_data = df_engine_failure_modelling[numerical_features + categorical_features]

# Define target variable
y_data = df_engine_failure_modelling[target]

print("[Data Preparation] Dataset formulation is successfully performed.")

# 8. Data splitting - train_test
# Split the dataset into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_data,            # Predictors (X)
                                                    y_data,            # Target variable (y)
                                                    test_size=0.2,     # 20% of the data is reserved for testing
                                                    stratify = y_data, # Keep the class distribution same in training and testing data
                                                    random_state=42    # Ensures reproducibility by setting a fixed random seed
                                                    )


# 9. Saving dataset Locally
X_train.to_csv("predictive_maintenance_X_train_data.csv",index=False)
X_test.to_csv("predictive_maintenance_X_test_data.csv",index=False)
y_train.to_csv("predictive_maintenance_Y_train_data.csv",index=False)
y_test.to_csv("predictive_maintenance_Y_test_data.csv",index=False)

files_to_upload = ["predictive_maintenance_X_train_data.csv",
                   "predictive_maintenance_X_test_data.csv",
                   "predictive_maintenance_Y_train_data.csv",
                   "predictive_maintenance_Y_test_data.csv"]

print("[Data Preparation] Dataset splitting is successfully performed.")

# 10. Uploading dataset to HF dataset space
for file_path in files_to_upload:
    api.upload_file(
        path_or_fileobj=file_path,
        path_in_repo=file_path.split("/")[-1],  # just the filename
        repo_id="svpuranik/predictive-maintenance-project-data-deployment",
        repo_type="dataset",
        commit_message=f"Add to HuggingFace DataSet {file_path}"
    )

print("[Data Preparation] Dataset upload is successfully performed.")
