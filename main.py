import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb

from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

dtype_dict = {
    'startYear': 'float32',
    'runtimeMinutes': 'float32',
    'averageRating': 'float32',
    'numVotes': 'int32',
    'primaryTitle': 'string',
    'genres': 'string',
    'titleType': 'category'  # Use category for string columns with few unique values
}


def clean_imdb_data():
    """Clean the IMDb dataset by handling missing values and type conversions"""
    # df1 = pd.read_csv('title.basics.tsv.gz', compression='gzip', sep='\t', dtype='unicode')
    # df2 = pd.read_csv('title.ratings.tsv.gz', compression='gzip', sep='\t', dtype='unicode')
    # merged_df = pd.merge(df1, df2, on='tconst', how='left')
    # merged_df.to_csv('basics_ratings.csv', index=False)
    # Replace with NaN during read
    # imdb = pd.read_csv('basics_ratings.csv', dtype=dtype_dict, na_values='\\N')

    # # Create primaryGenre column, handling missing values
    # imdb['primaryGenre'] = imdb['genres'].fillna('Unknown').str.split(',').str[0]
    # imdb = imdb.replace("\\N", np.nan)
    # # Remove rows with missing values in key columns
    # key_columns = ['startYear', 'runtimeMinutes', 'averageRating', 'numVotes', 'primaryTitle']
    # imdb = imdb.dropna(subset=key_columns)

    # imdb.drop(columns=['endYear','originalTitle','Unnamed: 0'], inplace=True)
    # imdb = imdb[imdb['titleType'].isin(['movie', 'tvMovie'])]
    # imdb = imdb[~imdb['primaryGenre'].isin(['Unknown', 'Reality-TV', 'Film-Noir', 'Talk-Show', 'News'])]

    # merging principals
    # print("merging for principals")
    # df4 = pd.read_csv('title.principals.tsv.gz', compression='gzip', sep='\t',
    #                   usecols=['tconst', 'nconst', 'category'],  # Only read needed columns
    #                   dtype={'tconst': 'string', 'nconst': 'string', 'category': 'category'})
    # imdb = pd.merge(imdb, df4, on='tconst', how='inner')
    #imdb = imdb.replace("\\N", np.nan)
    #imdb.dropna(subset=['category'], inplace=True)
    #imdb.drop(columns=['job', 'characters'], inplace=True)
    #imdb.to_csv('basics_ratings_principals.csv',index=False)

    imdb = pd.read_csv('basics_ratings_principals.zip',
                       dtype=dtype_dict,
                       na_values='\\N',
                       compression='zip')

    desired_width = 320
    pd.set_option('display.width', desired_width)
    pd.set_option('display.max_columns', 15)

    imdb = imdb[imdb['startYear'] >= 1980]
    imdb = imdb[imdb['startYear'] <= 2024]
    imdb = imdb[imdb['numVotes']>1000]
    imdb = imdb[imdb['runtimeMinutes']<350]
    imdb = imdb[imdb['runtimeMinutes']>80]
    imdb = imdb[imdb['isAdult']==0]


    print("Displaying first rows")
    print(imdb.head)
    print("Displaying shape of dataset:")
    print(imdb.shape)
    print("Display columns:")
    print(imdb.columns)
    print("Displaying null values")
    print(imdb.isna().sum())
    print('unique tconst values',imdb['tconst'].nunique())
    print("max runtime:", imdb['runtimeMinutes'].max())
    print("min runtime:", imdb['runtimeMinutes'].min())


    return imdb


def analyze_imdb_data(imdb):
    """
    Comprehensive analysis of IMDb dataset including visualizations,
    correlation analysis, and outlier detection
    """
    # Clean the data first
    imdb = clean_imdb_data()

    # Numerical columns to analyze
    numeric_columns = ['startYear', 'runtimeMinutes', 'averageRating', 'numVotes']
    dist_columns = ['startYear', 'averageRating']

    # Create a figure for distribution plots
    plt.figure(figsize=(15, 10))
    for i, col in enumerate(dist_columns, 1):
        plt.subplot(2, 1, i)
        sns.histplot(data=imdb, x=col, kde=True)
        plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.savefig('distributions.png')
    plt.show()
    plt.close()

    # Box plots for outlier visualization
    plt.figure(figsize=(15, 8))
    for i, col in enumerate(numeric_columns, 1):
        plt.subplot(2, 2, i)
        sns.boxplot(data=imdb, y=col)
        plt.title(f'Box Plot of {col}')
    plt.tight_layout()
    plt.savefig('outlier.png')
    plt.show()
    plt.close()

    # Correlation analysis
    correlation_matrix = imdb[numeric_columns].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Correlation Matrix')
    plt.savefig('correlation.png')
    plt.show()
    plt.close()

    # Genre analysis
    plt.figure(figsize=(12, 6))
    imdb['primaryGenre'].value_counts().head(10).plot(kind='bar')
    plt.title('Top 10 Primary Genres')
    plt.xticks(rotation=45)
    plt.savefig('top10genre.png')
    plt.show()
    plt.close()

    # Average rating by genre
    plt.figure(figsize=(12, 6))
    genre_ratings = imdb.groupby('primaryGenre')['averageRating'].mean().sort_values(ascending=False)
    genre_ratings.head(10).plot(kind='bar')
    plt.title('Average Rating by Genre (Top 10)')
    plt.xticks(rotation=45)
    plt.show()

    # Outlier detection
    outliers_summary = {}
    for col in numeric_columns:
        Q1 = imdb[col].quantile(0.25)
        Q3 = imdb[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = imdb[(imdb[col] < lower_bound) | (imdb[col] > upper_bound)][col]
        outliers_summary[col] = {
            'count': len(outliers),
            'percentage': (len(outliers) / len(imdb)) * 100,
            'min': outliers.min() if not outliers.empty else None,
            'max': outliers.max() if not outliers.empty else None
        }

    return imdb, outliers_summary, correlation_matrix


def print_analysis_results(df, outliers_summary, correlation_matrix):
    """Print the analysis results in a formatted way"""
    print("Data Analysis")
    print("-" * 50)
    print("\nDataset Summary:")
    print("-" * 50)
    print(f"Total number of records: {len(df)}")
    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nOutlier Analysis:")
    print("-" * 50)
    for col, stats in outliers_summary.items():
        print(f"\n{col}:")
        print(f"Number of outliers: {stats['count']}")
        print(f"Percentage of outliers: {stats['percentage']:.2f}%")
        print(f"Min outlier value: {stats['min']}")
        print(f"Max outlier value: {stats['max']}")

    print("\nStrong Correlations (|r| > 0.3):")
    print("-" * 50)
    for i in range(len(correlation_matrix.columns)):
        for j in range(i + 1, len(correlation_matrix.columns)):
            if abs(correlation_matrix.iloc[i, j]) > 0.3:
                print(
                    f"{correlation_matrix.index[i]} vs {correlation_matrix.columns[j]}: {correlation_matrix.iloc[i, j]:.3f}")


def extract_and_transform_features(df):
    """
    Extract and transform variables for modeling with consistent feature names
    """
    print("Variable Extraction and Transformation")
    print("-" * 50)


    # Encode the 'nconst' column
    label_encoder = LabelEncoder()
    df['nconst_encoded'] = label_encoder.fit_transform(df['nconst'])

    # Count the number of appearances for each 'nconst'
    nconst_counts = df['nconst'].value_counts()
    df['nconst_appearance_count'] = df['nconst'].map(nconst_counts)

    # Create copy of dataframe with selected features
    features_df = df[['titleType', 'startYear',
                      'runtimeMinutes', 'numVotes', 'genres', 'primaryGenre',
                      'averageRating',
                      'nconst_encoded', 'nconst_appearance_count']].copy()

    # One-hot encode genres fuckk pandas !! sklearn ohe
    genre_dummies = features_df['genres'].str.get_dummies(sep=',')

    # Drop the original genres column and combine with genre dummies
    features_df = features_df.drop('genres', axis=1)
    features_df = pd.concat([features_df, genre_dummies], axis=1)

    # Handle categorical variables
    label_encoders = {}
    categorical_columns = ['titleType','primaryGenre']

    for column in categorical_columns:
        label_encoders[column] = LabelEncoder()
        features_df[column] = label_encoders[column].fit_transform(features_df[column])

    # Scale numerical features
    scaler = StandardScaler()
    numerical_columns = ['startYear', 'runtimeMinutes', 'numVotes', 'nconst_appearance_count']
    features_df[numerical_columns] = scaler.fit_transform(features_df[numerical_columns])

    print("\nFinal features for modeling:")
    print(features_df.columns.tolist())

    return features_df, label_encoders, scaler


def split_data(features_df, target_column='averageRating', test_size=0.2, random_state=42):
    """
    Step 3: Split data into training and testing sets
    """
    print("\nData Splitting")
    print("-" * 50)

    # Separate features and target
    X = features_df.drop(target_column, axis=1)
    y = features_df[target_column]

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    print(f"X Training set first rows: \n{X_train.head()}" )

    return X_train, X_test, y_train, y_test


def build_model(X_train, X_test, y_train, y_test):
    # Initialize XGBoost model with tuned parameters
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        max_depth=6,
        learning_rate=0.05,
        n_estimators=300,
        min_child_weight=5,
        subsample=0.9,
        colsample_bytree=0.9,
        gamma=0.1,
        random_state=42,
        tree_method='hist'  # Adding this for better compatibility
    )

    # Fit the model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    return model, X_train, X_test, y_train, y_test, y_pred


def model_evaluation(X_train, X_test, y_train, y_test):
    model, X_train, X_test, y_train, y_test, y_pred = build_model(X_train, X_test, y_train, y_test)

    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    mae = np.mean(np.abs(y_test - y_pred))

    print(f"R-squared Score: {r2:.4f}")
    print(f"Root Mean Squared Error: {rmse:.4f}")
    print(f"Mean Absolute Error: {mae:.4f}")

    # Feature importance analysis
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\nFeature Importance:")
    print(feature_importance)

    # Visualizations
    # Actual vs Predicted Ratings Graph
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Ratings')
    plt.ylabel('Predicted Ratings')
    plt.title('Actual vs Predicted Ratings')
    plt.tight_layout()
    plt.savefig('actual_vs_predicted_plot.png')
    plt.show()

    return model, feature_importance


def full_modeling_pipeline(df):
    """
    Run the complete modeling pipeline
    """
    # Step 2: Extract and transform features
    features_df, label_encoders, scaler = extract_and_transform_features(df)

    # Step 3: Split the data
    X_train, X_test, y_train, y_test = split_data(features_df)

    # Step 4: Build and evaluate the model
    model, feature_importance = model_evaluation(X_train, X_test, y_train, y_test)

    return model, label_encoders, scaler, feature_importance


def predict_movie_ratings(model, movies_data, imdb, label_encoders, scaler, print_details=True):
    """
    Predict ratings for specific movies with aggregated crew information
    """
    # Create a copy to avoid modifying original data
    prediction_df = movies_data.copy()

    # Create and fit label encoder for nconst using the full dataset
    nconst_encoder = LabelEncoder()
    nconst_encoder.fit(imdb['nconst'])

    # For each movie, handle the nconst encoding
    if isinstance(prediction_df['nconst'].iloc[0], list):  # If nconst is already a list
        for idx, row in prediction_df.iterrows():
            # Get encoded values for all crew members
            nconst_encoded_values = nconst_encoder.transform(row['nconst'])
            # Use median for the encoding
            prediction_df.at[idx, 'nconst_encoded'] = np.median(nconst_encoded_values)

            # Calculate appearance count as the mean of all crew members
            nconst_counts = imdb['nconst'].value_counts()
            appearance_counts = [nconst_counts.get(nconst, 1) for nconst in row['nconst']]
            prediction_df.at[idx, 'nconst_appearance_count'] = np.mean(appearance_counts)
    else:  # If nconst is still individual values
        # Transform individual nconst values
        prediction_df['nconst_encoded'] = nconst_encoder.transform(prediction_df['nconst'])

        # Count appearances (map from original data)
        nconst_counts = imdb['nconst'].value_counts()
        prediction_df['nconst_appearance_count'] = prediction_df['nconst'].map(nconst_counts).fillna(1)

    # Create initial feature DataFrame
    movie_features = prediction_df[['titleType', 'startYear', 'runtimeMinutes', 'numVotes',
                                    'primaryGenre', 'nconst_encoded', 'nconst_appearance_count']].copy()

    # Encode categorical variables
    for col in ['titleType', 'primaryGenre']:
        movie_features[col] = label_encoders[col].transform(movie_features[col])

    # Define the exact order of genre columns as they appeared during training
    genre_order = ['Action', 'Adventure', 'Animation', 'Biography', 'Comedy', 'Crime',
                   'Documentary', 'Drama', 'Family', 'Fantasy', 'History', 'Horror',
                   'Music', 'Musical', 'Mystery', 'News', 'Romance', 'Sci-Fi', 'Sport',
                   'Thriller', 'War', 'Western']

    # Handle genre encoding
    # Create genre dummies for the prediction data
    genre_dummies = prediction_df['genres'].str.get_dummies(sep=',')

    # Ensure all genre columns are present and in the correct order
    for genre in genre_order:
        if genre not in genre_dummies.columns:
            genre_dummies[genre] = 0

    # Reorder columns to match training data
    genre_dummies = genre_dummies[genre_order]

    # Combine features with genre dummies
    movie_features = pd.concat([movie_features, genre_dummies], axis=1)

    # Scale numerical features
    numerical_columns = ['startYear', 'runtimeMinutes', 'numVotes', 'nconst_appearance_count']
    movie_features[numerical_columns] = scaler.transform(movie_features[numerical_columns])

    # Make predictions
    predicted_ratings = model.predict(movie_features)
    prediction_df['predicted_rating'] = predicted_ratings

    if print_details:
        for idx, movie in prediction_df.iterrows():
            print(f"\nMovie: {movie['primaryTitle']}")
            print(f"Year: {int(movie['startYear'])}")
            print(f"Genres: {movie['genres']}")
            print(f"Runtime: {int(movie['runtimeMinutes'])} minutes")
            print(f"Number of votes: {int(movie['numVotes'])}")
            print(f"Predicted Rating: {movie['predicted_rating']:.2f}")
            print(f"Actual Rating: {movie['averageRating']:.2f}")
            print(f"Difference: {abs(movie['predicted_rating'] - movie['averageRating']):.2f}")
            print("-" * 50)

    return prediction_df


def get_movies_by_titles(imdb, titles, chunk_size=1000):
    """
    Get unique movies from the dataset by their titles, processing in chunks
    """
    # Get initial matches
    matches = imdb[imdb['primaryTitle'].str.contains('|'.join(titles), case=False, regex=True)]

    # Initialize empty DataFrame for results
    grouped_matches = pd.DataFrame()

    # Process in chunks
    for chunk_start in range(0, len(matches), chunk_size):
        chunk = matches.iloc[chunk_start:chunk_start + chunk_size]

        # Group chunk
        chunk_grouped = chunk.groupby(['tconst'], observed=True).agg({
            'primaryTitle': 'first',
            'titleType': 'first',
            'startYear': 'first',
            'runtimeMinutes': 'first',
            'genres': 'first',
            'averageRating': 'first',
            'numVotes': 'first',
            'primaryGenre': 'first',
            'nconst': list,
            'category': list
        }).reset_index()

        grouped_matches = pd.concat([grouped_matches, chunk_grouped])

    return grouped_matches

imdb = clean_imdb_data()
imdb, outliers_summary, correlation_matrix = analyze_imdb_data(imdb)
print_analysis_results(imdb, outliers_summary, correlation_matrix)
model, label_encoders, scaler, feature_importance = full_modeling_pipeline(imdb)


# Example usage for multiple movies:
movie_titles = ['The Matrix', 'Inception','Barbie']
movies_to_predict = get_movies_by_titles(imdb, movie_titles)
predictions = predict_movie_ratings(model, movies_to_predict, imdb, label_encoders, scaler)