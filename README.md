# IMDB Movie Prediction Analysis

A predictive model trained on different features from the official IMDB Non-Commercial Site to predict the averageRating of a movie.

Dataframe sourced from IMDB official website. https://developer.imdb.com/non-commercial-datasets/

## Installation

```bash
pip install pandas seaborn matplotlib numpy xgboost scikit-learn
```


## Data Collection

The compressed files merged to create the dataframe are the title basics, principals and ratings. These files contained 
the most numeric features like runtimeMinutes and startYear. Features like director and writer from the crew file were already 
included in principals. The akas file was also not taken because the ratings of the films did not differ from each other within 
these aspects.

As these files contained large quantities of information, they were merged twice at a time, underwent a elementary cleaning process 
ie. null values removed to reduce the dataframe size before continuing with the merging. 

The final merged CSV File is saved as basics_ratings_principals.csv. This file is used then to read the data. The 
basic cleaning and merging of files that took place is left in the code as reference to understand how it works, but was commented
out so it does not run.


```console
Displaying first rows
              tconst titleType    primaryTitle   originalTitle  isAdult   startYear  endYear  runtimeMinutes                 genres  averageRating  numVotes primaryGenre     nconst             category
113        tt0035423     movie  Kate & Leopold  Kate & Leopold        0     2001.0      NaN           118.0  Comedy,Fantasy,Romance            6.4     90993       Comedy  nm0000212              actress
114        tt0035423     movie  Kate & Leopold  Kate & Leopold        0     2001.0      NaN           118.0  Comedy,Fantasy,Romance            6.4     90993       Comedy  nm0413168                actor
115        tt0035423     movie  Kate & Leopold  Kate & Leopold        0     2001.0      NaN           118.0  Comedy,Fantasy,Romance            6.4     90993       Comedy  nm0000630                actor
116        tt0035423     movie  Kate & Leopold  Kate & Leopold        0     2001.0      NaN           118.0  Comedy,Fantasy,Romance            6.4     90993       Comedy  nm0005227                actor
117        tt0035423     movie  Kate & Leopold  Kate & Leopold        0     2001.0      NaN           118.0  Comedy,Fantasy,Romance            6.4     90993       Comedy  nm0005169              actress
...              ...       ...             ...             ...      ...        ...      ...             ...                     ...            ...       ...          ...        ...                  ...
4934329    tt9916362     movie           Coven        Akelarre        0     2020.0      NaN            92.0           Drama,History            6.4      5985        Drama  nm0284765               editor
4934330    tt9916362     movie           Coven        Akelarre        0     2020.0      NaN            92.0           Drama,History            6.4      5985        Drama  nm2857592     casting_director
4934331    tt9916362     movie           Coven        Akelarre        0     2020.0      NaN            92.0           Drama,History            6.4      5985        Drama  nm1486091     casting_director
4934332    tt9916362     movie           Coven        Akelarre        0     2020.0      NaN            92.0           Drama,History            6.4      5985        Drama  nm7266158     casting_director
4934333    tt9916362     movie           Coven        Akelarre        0     2020.0      NaN            92.0           Drama,History            6.4      5985        Drama  nm1409074  production_designer

[1329956 rows x 15 columns]>

Displaying shape of dataset:
(1329956, 15)

Display columns:
Index(['tconst', 'titleType', 'primaryTitle', 'originalTitle', 'isAdult', 'startYear', 'endYear', 'runtimeMinutes', 'genres', 'averageRating', 'numVotes', 'primaryGenre', 'nconst', 'category'], dtype='object')

unique tconst values: 37398
```


## Data Analysis and Visualisation

Conducted outlier analysis with the analyse_imdb_data() and print_analysis_results() functions.
```console
Outlier Analysis

startYear:
Number of outliers: 66093
Percentage of outliers: 6.20%
Min outlier value: 1874.0
Max outlier value: 1959.0

runtimeMinutes:
Number of outliers: 9795
Percentage of outliers: 0.92%
Min outlier value: 179.0
Max outlier value: 59460.0

numVotes:
Number of outliers: 165259
Percentage of outliers: 15.50%
Min outlier value: 377
Max outlier value: 2989337

Strong Correlations (|r| > 0.3):
--------------------------------------------------
runtimeMinutes vs averageRating: 0.304
```

To help with data analysis, outlier identification and understanding the features and correlations in the dataset, 
matplotlib was used to create graphical representation of the data.

![Distribution graph](Images/distributions.png "Distribution Graph")
Distribution graph for startYear and averageRating

![Outlier graph](Images/outlier.png "Box Graph for Outliers")
Box graph to visualise outliers

![Correlation heatmap](Images/correlation.png "Correlation Heatmap")
Heatmap to visualise correlations

![top10genre graph](Images/top10genre.png "top10genre Graph")
Histogram to understand importance of different genres


## Data Preparation
Data preparation took place with the extraction of outlier data and removal of unnecessary variables.
Examples of unnecessary variables: 'job','endYear',''originalTitle'

**To clean the data:**
- duplicate entries were removed
- entries with null values were removed
- only non-adult movies were taken
- only entries where titleType = movie or tvMovie were taken

**To handle outliers:**
- startYear in the range of 1980 to 2024
- movies had to have more than 300 votes
- runtimeMinutes had to be more than 80

          
## Variable Extraction and Transformation
-  nconst values are encoded using a label encoder in the 'nconst_encoded' column.
- 'nconst_appearance_count' variable is introduced by mapping the count of each 'nconst' from 'nconst_counts' back to the dataset. 
This variable was introduced to gauge the popularity of a particular crew member.
- 'primaryGenre' variable is introduced by splitting the array of genres of a film and taking the first.
This variable was introduced to better sort the films.
- 'genres' column is one-hot encoded.
- Categorical columns ie. 'titleType' and 'primaryGenre' are label encoded.
- Numerical columns ie. 'startYear', 'runtimeMinutes', 'numVotes' and 'nconst_appearance_count' are scaled.

```console
Feature Extraction and Transformation
--------------------------------------------------
Final features for modeling:
['titleType', 'startYear', 'runtimeMinutes', 'numVotes', 'primaryGenre', 'averageRating', 'nconst_encoded', 'nconst_appearance_count', 'Action', 'Adventure', 'Animation', 'Biography', 'Comedy', 'Crime', 'Documentary', 'Drama', 'Family', 'Fantasy', 'History', 'Horror', 'Music', 'Musical', 'Mystery', 'News', 'Romance', 'Sci-Fi', 'Sport', 'Thriller', 'War', 'Western']
```

## Data Splitting
- Splits the data into training and test sets for model validation
- Takes 'averageRating' as the target variable by default
- Uses an 80-20 train-test split
- Returns four datasets: X_train, X_test (features) and y_train, y_test (target ratings)
```console

Data Splitting
--------------------------------------------------
Training set shape: (611455, 29)
Testing set shape: (152864, 29)
X Training set first rows: 
         titleType  startYear  runtimeMinutes  numVotes  primaryGenre  nconst_encoded  nconst_appearance_count  ...  News  Romance  Sci-Fi  Sport  Thriller  War  Western
4289744          0   0.887909       -1.092469 -0.060049             5          191231                -0.217578  ...     0        0       0      0         0    0        0
4585210          0   0.887909        0.960400 -0.170023             5           69902                 0.267500  ...     0        0       0      0         1    0        0
902226           1  -1.167747       -0.567316 -0.273068             4           28261                 0.487991  ...     0        0       0      0         0    0        0
523148           0  -2.419016       -0.806022 -0.274878             7            3699                 0.355697  ...     0        0       0      0         0    0        0
2493280          0   1.066662       -0.996986 -0.201876             0          109643                -0.526265  ...     0        0       0      0         0    0        0
```

## Modeling
The choice of model was between XGBoost and Random Forest Regressor. 

XGBoost Regressor model was chosen at the end for producing more accurate prediction results. As we have taken care of many outlier data
in the data cleaning, the sensitivity of XGBoost towards them should not have a significant negative effect.

Key parameters include:

- max_depth=6: Controls tree depth
- learning_rate=0.05: Small learning rate for better generalization
- n_estimators=300: Number of trees
- other parameters to control overfitting

Variables chosen :  'titleType', 'isAdult', 'startYear',
                    'runtimeMinutes', 'numVotes', 'genres', 'primaryGenre',
                    'averageRating','nconst_encoded', 
                    'nconst_appearance_count'


## Model Evaluation

- Calculates the mean squared error, r2 and mean absolute error of the model.
- Generates a feature importance analysis to identify the most important features
- Generates visualisations to better understand the model behaviour

```console
R-squared Score: 0.5202
Root Mean Squared Error: 0.8095
Mean Absolute Error: 0.6004

Feature Importance:
                    feature  importance
18                   Horror    0.317855
13              Documentary    0.161565
14                    Drama    0.074267
9                 Animation    0.064639
7                    Action    0.058775
24                   Sci-Fi    0.041646
2            runtimeMinutes    0.027387
26                 Thriller    0.024835
4              primaryGenre    0.024797
3                  numVotes    0.023783
23                  Romance    0.017579
10                Biography    0.016715
8                 Adventure    0.015083
11                   Comedy    0.014050
0                 titleType    0.013442
16                  Fantasy    0.010764
12                    Crime    0.010406
21                  Mystery    0.009701
1                 startYear    0.009654
17                  History    0.009221
15                   Family    0.008613
5            nconst_encoded    0.007482
27                      War    0.007266
20                  Musical    0.006569
19                    Music    0.006392
6   nconst_appearance_count    0.006295
25                    Sport    0.004581
28                  Western    0.004503
22                     News    0.002135

Movie: The Matrix Reloaded
Year: 2003
Genres: Action,Sci-Fi
Runtime: 138 minutes
Number of votes: 645336
Predicted Rating: 7.64
Actual Rating: 7.20
Difference: 0.44
--------------------------------------------------

Movie: The Matrix Revolutions
Year: 2003
Genres: Action,Sci-Fi
Runtime: 129 minutes
Number of votes: 555665
Predicted Rating: 7.01
Actual Rating: 6.70
Difference: 0.31
--------------------------------------------------

Movie: Barbie
Year: 2023
Genres: Adventure,Comedy,Fantasy
Runtime: 114 minutes
Number of votes: 586648
Predicted Rating: 6.91
Actual Rating: 6.80
Difference: 0.11
--------------------------------------------------
```
Graph of the actual vs predicted ratings to visualise the accuracy of the model
![top10genre graph](Images/actual_vs_predicted_plot.png "top10genre Graph")

## Conclusion
The model explains about 52% of the variance in movie ratings. 
Based on Root Mean Squared Error, predictions are off by 0.81 stars on average.

**Optimisation**

With more resources available, adding more numerical features with higher correlations to averageRating such as budget and box_office
would be able to increase the models accuracy.

## Author
Developed by Yashena Thiagaraja