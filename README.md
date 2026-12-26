# Predicting Delivery Times with Feature Engineering

Workora Data Science internship, Task 3. This project predicts how many minutes a food delivery takes. It compares a baseline, a linear regression and a random forest in one scikit-learn pipeline, and shows that good features and an honest comparison matter more than a fancy model.

The data is made up (2,000 deliveries from January to June 2026 in five zones of one city) and describes no real person or business.

## Files

| File | What it is |
|---|---|
| `delivery-model-completed.ipynb` | The completed notebook with plots, features, pipeline, results and written explanations |
| `delivery_model_completed.py` | The same code as a plain Python script |
| `ds_delivery_times_v1.csv` | The data: order time, zone, distance, weather, traffic, items, vehicle and delivery minutes |

## The data

| Column | What it holds |
|---|---|
| `order_time` | date and time of the order |
| `zone` | Airport Road, Old City, Riverside, Tech Park or University |
| `distance_km` | trip length in kilometres |
| `weather` | Clear, Cloudy, Rain or Heavy rain (53 empty) |
| `traffic_level` | 1 (light) to 5 (very heavy) (40 empty) |
| `items` | number of items in the order |
| `vehicle` | Bicycle, Motorbike or Scooter |
| `delivery_minutes` | **what we predict**: minutes from order to door |

## What the project does

1. **Look at the data:** counts the missing values and plots delivery time against distance, hour of day and weather.
2. **Create features:** `hour`, `rush_hour` (lunch and dinner peaks), `weekend`, and `dist_x_traffic` (distance multiplied by traffic). Each has a reason, and none is built from `delivery_minutes`, so there is no leakage.
3. **Split and baseline:** an 80/20 train and test split (1,600 and 400 rows), and a baseline that always predicts the training average (30.76 minutes).
4. **One pipeline, two models:** fills gaps, encodes categories and trains a linear regression and a random forest (200 trees), compared with 5-fold cross-validation on the training rows.
5. **Choose and explain:** a recommendation with numbers from the results table.

## Results

| Model | Cross-validation MAE (5 folds) | Test MAE |
|---|---|---|
| Baseline (training average) | not needed | 8.56 minutes |
| Linear regression | 4.73 (spread 0.10) | **4.80 minutes** |
| Random forest, 200 trees | 5.18 (spread 0.18) | 5.17 minutes |

MAE is the mean absolute error: on average, how many minutes the prediction is off.

## Main takeaways

- Both models cut the baseline's error by about 40% or more, and the linear model cuts it by 44%.
- The new features helped both models by about 0.2 minutes. With only the original columns the test MAE was 5.00 (linear) and 5.38 (forest).
- **Recommendation: linear regression.** It has the lowest test error, trains in a fraction of a second, and each coefficient can be explained to the operations team. For example, heavy rain adds about 6.4 minutes compared with clear weather, and each kilometre adds about 2.6 minutes in light traffic but about 4.9 minutes in very heavy traffic.
- The simpler model wins because the effects in this data mostly add up in straight lines, which is what a linear model assumes.
- Cross-validation (4.73) is close to the test score (4.80), so the result is not a lucky split. The test rows were used only once, at the end.
- The model is still off by about 5 minutes on average, so it suits estimates, not promises.

## Leakage

No feature is built from `delivery_minutes` (for example, minutes per kilometre). That value does not exist when a new order comes in, and such a feature would make the test score look wonderful and the model useless. The check cell confirms that no feature is suspiciously close to the answer.

## How to run

**Google Colab (easiest):**
1. Go to https://colab.research.google.com and choose **File, then Upload notebook**, and pick `delivery-model-completed.ipynb`.
2. Open the Files panel (folder icon on the left) and drag in `ds_delivery_times_v1.csv`.
3. Click **Runtime, then Run all**.

**On your own computer:**

```bash
pip install numpy pandas matplotlib scikit-learn
python delivery_model_completed.py
```

Keep `ds_delivery_times_v1.csv` in the same folder as the script. For the notebook, also run `pip install notebook`, then `jupyter notebook`.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib.

## Notes

Random settings use `random_state=42`, so results repeat. A random forest's numbers can differ slightly between scikit-learn versions. The practice material was created by Workora, and the people, companies and events in it are made up.
