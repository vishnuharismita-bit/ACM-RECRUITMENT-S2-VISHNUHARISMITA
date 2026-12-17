TASK-1 Machine Failure Prediction:
we using machines  in many industries.Out of 10 if 3 machines failed it is easy to handle but imagine if we have 100000 and more machines. If machine fail out of 10000
how we will identify.To solve this kind of problems we need machine failure prediction.Before machine is going to fail we need to prdict it.So surely to predict this 
we need details of every machine in industry.These information about machines is stored in X.Our target is to find machine failure.If 0 then machine did not fail
and 1 machine failed.This can achieved with pipeline.It will first collect the raw data then clean and prepare them,then train the model,test model at last predict 
the model.
Import libraries:
First, imported the required libraries for this project. NumPy and Pandas are used for numerical calculations and handling the dataset. Matplotlib and Seaborn are
used for creating graphs and visualizations. Scikit-learn libraries are used for splitting data, preprocessing, building machine learning models, tuning model
parameters, and evaluating model performance. These libraries help us perform the complete machine learning process easily.

Question-1-Train models and pick the best one:
The main aim of this question is to build different machine learning models and find which model is best at predicting whether a machine will fail or not. For this,
first separate the input features and the target column. The input features contain information about the machine, such as air temperature, process temperature, 
rotational speed, torque and tool wear. The target column, Machine failure, tells us whether the machine failed or did not fail.Before training the models,  divided
the dataset into training and testing data. Training data is used to teach the model by helping it understand the relationship between the machine details and the 
failure results. Testing data is used to check how well the trained model works on new data that it has not seen before. This helps us understand whether the model
has learned the patterns properly.One important problem in this dataset is class imbalance. The number of machines that do not fail is much higher than the number
of machines that fail. Because of this, a model may mostly predict that machines will not fail and still get high accuracy. To handle this problem,  use class 
balancing so that the model also gives importance to the failure class.After preparing the data, trained different classification models and compared their
performance. used different evaluation metrics such as accuracy, precision, recall, F1-score, ROC-AUC and PR-AUC, also used a confusion matrix to understand the 
number of correct and incorrect predictions. Accuracy tells us the overall number of correct predictions, precision tells us how many predicted failures were actually
failures, and recall tells us how many actual failures the model was able to identify.experimented with different decision thresholds to find a suitable threshold
that gives a better F1-score. used validation data for threshold selection instead of using the test data. This is important because the test data should only be
used for the final evaluation.Finally, compared the performance of all the trained models and selected the best model based on its evaluation results. The main
purpose was not just to get high accuracy but also to choose a model that could identify machine failures properly. The selected model can then be used to predict 
whether a machine is likely to fail when new machine information is given.

Question-2 Understand and clean the data:
The main aim of this task is to understand the dataset and identify any problems before using it for machine learning. The dataset contains different details about
machines, such as air temperature, process temperature, rotational speed, torque, tool wear and machine type. These details help to understand the working conditions
of machines and predict whether a failure may happen.First, the dataset is explored by checking its shape, column names and data types. Checking the shape helps to
understand the total number of rows and columns present in the dataset. Column names show what information is available, while data types help to identify whether
the values are numerical or categorical.Next, missing values and duplicate rows are checked. Missing values mean that some information is not available in the dataset
while duplicate rows mean that the same records are repeated. These problems need to be identified because they may affect the analysis and model performance.
Statistical descriptions are also checked to understand the numerical features, including their average, minimum, maximum and standard deviation. Categorical columns
are checked separately because they contain text-based values and cannot be explained using numerical averages.After checking the dataset, duplicate rows are removed
to avoid repeated information. The distribution of the Machine failure column is also checked to understand how many machines failed and how many did not fail. The 
failure percentage is calculated to get a clearer idea about the difference between the two classes.From this analysis, it becomes clear that machine failures are 
less common compared to machines that do not fail. This is an important observation because it explains why class imbalance needs to be handled during model training.
Finally, the cleaned dataset is prepared for further visualization and model building. This step helps to make sure that the available information is properly
checked and organized before applying machine learning algorithms.

Question-3 Explore the data and prepare it for models:
The main aim of this task is to explore the dataset, understand the patterns in different machine features and prepare the data for model training. Before building
machine learning models, it is important to understand how the features are distributed and how they are related to machine failures.First, different visualizations
are created to understand the dataset. At least five plots are used, including histograms, bar charts, box plots and scatter plots. Each visualization provides 
different information about the data. Histograms show how numerical values are distributed, bar charts help to compare different categories, box plots show the
spread of values and possible outliers, and scatter plots help to understand the relationship between two numerical features.By observing these plots, the differences
between failed and non-failed machines can be understood. Features such as air temperature, process temperature, rotational speed, torque and tool wear are compared
to identify possible patterns related to machine failures.After studying the visualizations, three important findings are identified based on the patterns observed
in the dataset. These findings help to understand which machine conditions may be related to failures and which features could be useful for prediction.Next, feature 
engineering is performed by creating at least three new columns using the existing features. Feature engineering means creating additional information from the 
columns that are already available in the dataset. These new features may help the model understand the data better and identify patterns that may not be clearly 
visible from the original columns alone. The usefulness of these newly created features is also checked.Finally, the dataset is prepared for model training using
preprocessing techniques such as encoding and scaling. Encoding converts categorical values into numerical form so that machine learning models can use them. 
Scaling brings numerical features into a similar range, which helps certain models process the features properly.All these preprocessing steps are combined into a 
single Scikit-learn Pipeline. A pipeline makes the preprocessing process organized and ensures that the same steps are applied during training and testing. It also 
prevents data leakage because the preprocessing steps learn from the training data only and then apply the same transformations to the testing data.
Overall, this task helps to understand the dataset through visualizations, identify useful patterns, create additional features and prepare the data properly before
training the machine learning models.
