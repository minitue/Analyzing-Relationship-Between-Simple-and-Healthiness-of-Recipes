# Introduction
# Data
This dataset contains different recipes and their respective ratings, which has been scraped from food.com. Each recipe includes information such as the name, ingredients, nutritional facts, steps, ratings, and how long it takes to make it in minutes, amongst other features. There are **234,429 rows** at the rating/reviews level (each row is a rating/review) and **17 columns** total, however not all of them are relevant. Only the columns `minutes`, `n_steps`, `minutes`, and `rating` are important to us for analysis.

# Question
**Do recipes with higher ratings tend to be more simple (less ingredients, less time to make)?** Answering this question gives many different implications. For consumers, it helps us understand what we look for in recipes that may not be apparent. Some find satisfaction in finishing up a complicated recipe while others are content with quick, convenient meals. For recipe makers, this answer helps them determine how to frame their recipes for maximize customer satisfaction. Maybe they will find ways to simplify recipes that have never been done before, optimizing how to get the best flavors even when recipes are simple. Maybe it will encourage others to try different cuisines that they normally would not have tried if recipes were simpler. Point is, this question provides understanding of human actions, more than just the simple question itself.

# Data Cleaning
I decided to keep most of the columns in the main database because it will be needed later for predictions and model selection. The ones that were removed were long texts that were not necessary for analysis. They will be in the  Two new columns were added, which were `avg_rating`, which gives the average rating for one recipe, and `rating_missing`, which is a boolean that tells us whether or not that specific rating was not given an integer rating but rather a descriptive review instead.
<div style="overflow-x: auto; max-width: 100%;">
| name                                 |     id |   minutes |   contributor_id | submitted   | nutrition                                    |   n_steps |   n_ingredients |          user_id | date       |   rating |   avg_rating | rating_missing   |
|:-------------------------------------|-------:|----------:|-----------------:|:------------|:---------------------------------------------|----------:|----------------:|-----------------:|:-----------|---------:|-------------:|:-----------------|
| 1 brownies in the world    best ever | 333281 |        40 |           985201 | 2008-10-27  | [138.4, 10.0, 50.0, 3.0, 3.0, 19.0, 6.0]     |        10 |               9 | 386585           | 2008-11-19 |        4 |            4 | False            |
| 1 in canada chocolate chip cookies   | 453467 |        45 |          1848091 | 2011-04-11  | [595.1, 46.0, 211.0, 22.0, 13.0, 51.0, 26.0] |        12 |              11 | 424680           | 2012-01-26 |        5 |            5 | False            |
| 412 broccoli casserole               | 306168 |        40 |            50969 | 2008-05-30  | [194.8, 20.0, 6.0, 32.0, 22.0, 36.0, 3.0]    |         6 |               9 |  29782           | 2008-12-31 |        5 |            5 | False            |
| 412 broccoli casserole               | 306168 |        40 |            50969 | 2008-05-30  | [194.8, 20.0, 6.0, 32.0, 22.0, 36.0, 3.0]    |         6 |               9 |      1.19628e+06 | 2009-04-13 |        5 |            5 | False            |
| 412 broccoli casserole               | 306168 |        40 |            50969 | 2008-05-30  | [194.8, 20.0, 6.0, 32.0, 22.0, 36.0, 3.0]    |         6 |               9 | 768828           | 2013-08-02 |        5 |            5 | False            |
</div>

# Exploratory Data Analysis
These two histograms show the general shape of these two features. To make the Distribution of Prep Time more readable, I decided to limit it to 30 minutes or less, removing outliers that would have made it impossible to interpret. The data is quite right skewed, meaning the majority of recipes will have a low preparation time.

<iframe
  src="assets/minutes-histogram.html"
  width="800"
  height="600"
  frameborder="0"
></iframe>

The histogram of the number of steps is also right skewed, meaning there are few recipes that are actually higher than 40 minutes. Both of these combined means that recipes tend to lean to the more simple side.

<iframe
  src="assets/n-steps-histogram.html"
  width="800"
  height="600"
  frameborder="0"
></iframe>

For the bivariate analysis, I thought a heatmap would have been interesting to show. As seen below, it is clear that there is a concentrated area where high ratings and low number of ingredients meet. The majority of recipes are seen in this area, so there seems to be some relationship between these two variables.

<iframe
  src="assets/ingredients-vs-rating.html"
  width="800"
  height="600"
  frameborder="0"
></iframe>

This table is checking specifically how many ingredients are in each general group of `n_ingredients`, from most simplistic to most complicated.

| ingredient_group   |   mean |   count |
|:-------------------|-------:|--------:|
| (0, 5]             |   4.71 |   42121 |
| (5, 10]            |   4.66 |  115780 |
| (10, 15]           |   4.68 |   60128 |
| (15, 40]           |   4.7  |   13623 |

# Missingness
I'm using this to test MAR on different predictors

````
def missingness_testing(df, miss_col, other_col, stat='mean', n=1000):
    d = df[[miss_col, other_col]].copy()
    func = np.median if stat == 'median' else np.mean

    def diff(labels):
        vals = d[other_col].values
        return func(vals[labels]) - func(vals[~labels])

    labels = d[miss_col].values.astype(bool)
    obs = diff(labels)
    sims = np.array([diff(np.random.permutation(labels)) for _ in range(n)])
    return obs, (np.abs(sims) >= abs(obs)).mean()
````

#### Rating is MAR dependent on number of steps, number of ingredients, and minutes
- After permutation testing, using the difference of means as the test statistic, it seems that Rating is Missing at Random (MAR) dependent on these columns; all had a p-value of less than 0.05
- Minutes column had large outliers, so setting it to be the 99 percentile only gave us a better look at the graph. This made me realize that it could have been those outliers that made the number of minutes insignificant, so I tested it with both 99 percentile dataset and with the median instead and the p-values showed significance
- Outliers removed, mean:  (np.float64(12.707114095505887), np.float6(0.0))
- Normal Dataset, median:  (np.float64(5.0), np.float64(0.0))

<iframe
  src="assets/rating-missing-minutes-kde.html"
  width="800"
  height="600"
  frameborder="0"
></iframe>

# Hypothesis Testing
- Null: The average ratings of long recipes and quick recipes come from the same distributions.
- Alternate: The average ratings of long recipes and quick recipes come from different distributions.

I chose number of minutes because it shows how simple a recipe can be wiht a quick glance. If you see a short time while scrolling through a list of recipes, you would assume it's quick and easy.

These are the values given:
Median cooking time (cutoff): 35.0 minutes
Recipes: 81172 (39601 long, 41571 quick)
Observed statistic: -0.0315
p-value: 0.0

<iframe
  src="assets/empirical-distribution.html"
  width="800"
  height="600"
  frameborder="0"
></iframe>

With a small p-value, that means we reject the null. This can also be seen on the graph above.

# Prediction Problem
**Predicting average recipe rating from number of ingredients and how long the recipe takes (long or quick)** This is a regression problem as I am predicting an integer ranging from 0 to 5. For this question, number of ingredients is a numerical predictor while the `minutes` predictor I will be turning into a categorical variable where the cutoff will be the median, determining if a recipe is quick or long. I'm using RMSE for the test metric as it's easy to interpret and is commonly used for regression. I'm assuming that it's predicting at the moment the recipe is submitted before any reviews exist so we would only use the features known at that time rather than any of the other review information becomes available.

## Baseline Model
````
recipes['avg_rating'] = recipes.groupby('id')['rating'].transform('mean')
rec = recipes.drop_duplicates('id').dropna(subset=['avg_rating'])
rec = rec[rec['minutes'] > 0]

X = rec[['n_ingredients', 'minutes']]
y = rec['avg_rating']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=80)
cutoff = X_train['minutes'].median()
preproc = ColumnTransformer([
    ('scale', StandardScaler(), ['n_ingredients']),
    ('long_quick', Binarizer(threshold=cutoff), ['minutes']),   # 1 = long, 0 = quick
])
model = Pipeline([('preproc', preproc), ('reg', LinearRegression())])
model.fit(X_train, y_train)

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))
````
This is the code I used for the baseline model, which is what I described above. `n_ingredients` is quantitative and `minutes` was turned into an ordinal variable using a binarizer. I decided to split the training and test into 80/20 and the model ended up with these results.
Train RMSE: 0.640229147677487
Test RMSE:  0.6419038444493698
Test R²:    0.0005408541486709995
Dummy test RMSE: 0.6421044943739616
This means this baseline model does not do much better than the mean-only model, which means the features are not the best at prediction.

# Final Model
````
recipes['avg_rating'] = recipes.groupby('id')['rating'].transform('mean')
rec = recipes.drop_duplicates('id').dropna(subset=['avg_rating'])
rec = rec[rec['minutes'] > 0].merge(nutri, on='id').copy()
nutri_cols = [c for c in nutri.columns if c != 'id']
features = (['n_ingredients', 'minutes', 'n_steps'])

X, y = rec[features], rec['avg_rating']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape)

pipe = Pipeline([
    ('select', SelectFromModel(RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1))),
    ('rf', RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)),
])
param_grid = {'select__threshold': ['median', 'mean'],
              'rf__max_depth': [5, 10, 20],
              'rf__min_samples_leaf': [5, 20]}

final_model = GridSearchCV(pipe, param_grid, cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1)
final_model.fit(X_train, y_train)
````
In the final model, I decided to use Random Forest Regressor to select my predictors. I chose to use 3 predictors that determined how simple a recipe is. 