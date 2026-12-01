# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This model is a binary classifier that predicts whether a person earns more than $50K a year based on census attributes. It was built for the Udacity "Deploying a Scalable ML Pipeline with FastAPI" project in November 2026.

The model is a scikit-learn `RandomForestClassifier` (scikit-learn 1.9.1) with 100 trees, a maximum depth of 15, `min_samples_split=4`, and `random_state=42` for reproducibility. Categorical features are one-hot encoded with a `OneHotEncoder` (unknown categories are ignored at inference time), and the label is binarized with a `LabelBinarizer`. Continuous features are passed through unscaled, which is fine for a tree-based model. The trained model is saved to `model/model.pkl` and the encoder to `model/encoder.pkl`.

## Intended Use

The model is meant for learning and demonstration purposes. It shows how to train, test, and serve a model through a REST API with continuous integration. It can be used to explore how demographic and employment attributes relate to income in the 1994 census data.

It should not be used to make real decisions about individuals, such as hiring, lending, insurance, or housing. The data is old, the label is a coarse income threshold, and the model has uneven performance across groups (see below).

## Training Data

The data is the Census Income dataset (also called "Adult") from the UCI Machine Learning Repository, extracted from the 1994 US Census database. It has 32,561 rows and 15 columns: 6 continuous features (age, fnlgt, education-num, capital-gain, capital-loss, hours-per-week), 8 categorical features (workclass, education, marital-status, occupation, relationship, race, sex, native-country), and the `salary` label.

The classes are imbalanced. About 76% of people earn <=50K and about 24% earn >50K. Missing values appear as `?` in workclass, occupation, and native-country, and they're kept as their own category.

The data was split 80/20 into training and test sets with `train_test_split`, stratified on the label and using `random_state=42`. The training set has 26,048 rows.

## Evaluation Data

The evaluation data is the held-out 20% test split, which has 6,513 rows. It was processed with the encoder and label binarizer fitted on the training data, so no information from the test set leaked into training.

## Metrics

The model was evaluated with precision, recall, and F1 score, with >50K treated as the positive class. On the test set the model scored:

| Metric    | Score  |
|-----------|--------|
| Precision | 0.7950 |
| Recall    | 0.5861 |
| F1        | 0.6747 |

In plain terms, when the model predicts >50K it's right about 80% of the time, but it only finds about 59% of the people who actually earn >50K.

Performance was also measured on every value of every categorical feature, and the full results are in `slice_output.txt`. A few examples:

- sex: Female (2,158 rows) F1 0.6633, Male (4,355 rows) F1 0.6767. Recall is lower for women (0.53 vs 0.60).
- race: White (5,533 rows) F1 0.6781, Black (662 rows) F1 0.6316, Amer-Indian-Eskimo (73 rows) F1 0.4615.
- education: Masters F1 0.8753, Doctorate F1 0.8819, but HS-grad only 0.3671 because recall drops to 0.23.

## Ethical Considerations

The dataset includes sensitive attributes like race, sex, marital status, and native country, and the model uses them as features. That means its predictions can reflect, and reinforce, historical patterns of inequality in income. The slice results show the model doesn't perform equally across groups. For example, recall is noticeably lower for women and for some racial groups, so qualifying people in those groups are more likely to be missed.

Some slices are very small (a handful of rows for some countries), so their metrics are noisy and a perfect or zero score there doesn't mean much. Anyone using this model should look at the slice results rather than relying only on the overall numbers.

## Caveats and Recommendations

The data is from 1994, so income levels, job categories, and demographics have all changed since then, and the $50K threshold isn't adjusted for inflation. The model shouldn't be treated as representative of today's population.

The model favors precision over recall because of the class imbalance. If catching more >50K earners matters, try class weights, resampling, or tuning the decision threshold. Other ideas are hyperparameter tuning with cross-validation, trying gradient boosting models, and dropping or auditing the sensitive features to reduce bias. Model performance on slices should be re-checked any time the model is retrained.
